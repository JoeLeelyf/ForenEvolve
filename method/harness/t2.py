"""Tier T2: adapt the backbone with LoRA, then re-extract everything it touched.

T0 reads a cache. T1 rewrites the training images and still reads that cache for
evaluation, which is what lets a T1 row sit in the same archive as a T0 row
without an asterisk -- the thing being learned moves, the thing being measured
does not.

**T2 breaks that property, and it is the main cost, not the GPU time.** Adapting
the backbone invalidates every cached feature at once: dev, the five format
variants, the twelve held-out collections. All of them have to be extracted
again through the adapted backbone, and a T2 row is therefore not comparable to
a T0 or T1 row in the archive. Rows record ``backbone_adapted: true`` so nobody
has to remember.

Measured on this machine (DINOv3-H, 841M parameters, 224 crop, bf16):

    forward only          399 img/s @ bs 64     peak  3.9 GiB
    forward + backward    112 img/s @ bs 32     peak 27.3 GiB

So training is 3.6x the cost of inference and seven times the memory. LoRA does
not change that much: the adapters are small but the gradient still traverses
the whole network to reach them, so it saves optimiser state and weight
gradients (memory) rather than compute.

A candidate at 2 epochs therefore costs roughly

    train      37,231 x 2 / 112               =  11 min
    re-extract 65,034 x |views| / 399         = 2.7 min per view
    total                                     ~ 14-27 min

which is the same order as T1 (31-57 min measured), not the two orders of
magnitude the old estimate suggested -- that figure was for DINOv2-L at 336,
2.25x the pixels.

The plan is declarative for the same reason ``synth_plan`` is: the harness has to
be able to price and cap it before a single image is touched, and a program that
wrote its own training loop would pay per step with nothing watching.
"""

from __future__ import annotations

import os
import time
import copy
import random
from contextlib import ExitStack

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from harness.features import (
    CROP,
    RESIZE_VIEWS,
    CROP_VIEWS,
    GPU_VIEWS,
    MDS_AIGI_ROOT,
    load_backbone,
)
from harness.t1 import MANIFEST_DIR, OpCropSet
from harness.torch_heads import pick_device
from programs.detector_program import DetectorProgram, FeatureBundle

#: Ceiling on what a candidate may ask the backbone to do. Epochs are capped
#: rather than wall-clock alone because the wall check only fires between
#: stages, and a candidate asking for 20 epochs should be refused at pricing
#: time with a number it can act on rather than killed 40 minutes in.
LORA_MAX_EPOCHS = 4
LORA_MAX_RANK = 32
#: Images per epoch. The full pool is 37,231; capping keeps one candidate near
#: the length of the proposer session that produced it, which is the same
#: reasoning as T1's 12,000-row limit.
LORA_MAX_ROWS = 20000

DEFAULT_PLAN = {
    "r": 8,
    "alpha": 16,
    "dropout": 0.0,
    "targets": "attention",     # "attention" | "all-linear" | explicit list
    "epochs": 2,
    "lr": 1e-4,
    "batch_size": 32,
    "rows": 20000,
}

#: Which modules LoRA is attached to. Named rather than regexed so a plan is
#: readable and a typo is an error instead of a silent no-op that trains
#: nothing and reports a number.
#: Verified against the loaded model rather than assumed. DINOv3-H has 224
#: Linear layers: 32 each of q/k/v/o_proj in attention and 32 each of
#: gate/up/down_proj in the SwiGLU MLP. An earlier `all-linear` listed "fc1" and
#: "fc2", which match nothing here -- PEFT applies no adapter and reports no
#: error, so the arm trained exactly the attention-only configuration and
#: reported 2.62M trainable parameters, the same figure as the arm it was
#: supposed to differ from. Two configurations, one program, and a table row
#: that would have read as "MLP adaptation changes nothing".
TARGET_SETS = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],          # 128 layers
    "attention-qv": ["q_proj", "v_proj"],                           #  64 layers
    "attention-mlp": ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],         # 224 layers
    # Kept under the name the field uses, pointing at what it actually means
    # here. There is no separate "all-linear" beyond attention plus MLP.
    "all-linear": ["q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj"],
}


class LoRAPlanError(ValueError):
    """A plan the harness refuses to run, with the reason in the message."""


def normalise_plan(plan: dict | None) -> dict:
    """Fill defaults, validate, and refuse anything over the caps.

    Refusing at pricing time rather than clamping silently: a candidate that
    asked for rank 64 and quietly received 32 would report a number for a
    configuration it did not run.
    """
    import math
    if plan is not None and (not isinstance(plan, dict) or set(plan) - set(DEFAULT_PLAN)):
        raise LoRAPlanError("unknown LoRA plan fields")
    p = dict(DEFAULT_PLAN)
    p.update(plan or {})
    for key in ("r", "epochs", "rows", "batch_size"):
        if type(p[key]) is not int or p[key] < 1:
            raise LoRAPlanError(f"{key} must be a positive integer")
    if p["batch_size"] > 256:
        raise LoRAPlanError("batch_size exceeds 256")
    for key in ("alpha", "lr", "dropout"):
        if not isinstance(p[key], (int, float)) or not math.isfinite(p[key]):
            raise LoRAPlanError(f"{key} must be finite")
    if p["alpha"] <= 0 or not 0 < p["lr"] <= 1 or not 0 <= p["dropout"] < 1:
        raise LoRAPlanError("invalid alpha, learning rate or dropout")
    if int(p["r"]) > LORA_MAX_RANK:
        raise LoRAPlanError(f"lora rank {p['r']} > {LORA_MAX_RANK}")
    if int(p["epochs"]) > LORA_MAX_EPOCHS:
        raise LoRAPlanError(f"lora epochs {p['epochs']} > {LORA_MAX_EPOCHS}")
    if int(p["rows"]) > LORA_MAX_ROWS:
        raise LoRAPlanError(f"lora rows {p['rows']} > {LORA_MAX_ROWS}")
    t = p["targets"]
    if isinstance(t, str):
        if t not in TARGET_SETS:
            raise LoRAPlanError(
                f"unknown target set {t!r}; choose from {sorted(TARGET_SETS)} "
                f"or give an explicit list of module name suffixes")
        p["targets"] = TARGET_SETS[t]
    elif not isinstance(t, list) or not t or any(not isinstance(x, str) or not x for x in t):
        raise LoRAPlanError("targets must be a nonempty list of module suffixes")
    return p


def estimate_seconds(plan: dict, n_views: int, n_eval_rows: int = 65034) -> float:
    """Wall-clock estimate from the measured throughputs, before anything runs."""
    train = plan["rows"] * plan["epochs"] / 112.0
    extract = (plan["rows"] + n_eval_rows) * n_views / 399.0
    return train + extract


def _backbone_module(bb) -> torch.nn.Module:
    """The nn.Module behind a Backbone.

    ``load_backbone`` returns a forward closure rather than the module, so the
    module is only reachable through the closure cells. Reaching for a named
    attribute finds nothing and returns None, which then fails four frames later
    on ``.parameters()``.
    """
    for cell in (bb.forward.__closure__ or ()):
        v = cell.cell_contents
        if isinstance(v, torch.nn.Module):
            return v
    raise RuntimeError("could not recover the backbone module from the closure")



def _pair_adjacent(ep_manifest: pd.DataFrame, batch_size: int) -> pd.DataFrame:
    """Reorder so each represented pair lands inside a single batch.

    A pair is a synthesised row and the real it was built from, sharing
    ``_pair_id``. The reorder moves both members next to each other, which is
    what the contrastive objective needs: it compares the two against the rest
    of the batch, so a pair split across a batch boundary is a pair the loss
    never sees.

    Batch membership is determined purely by position in the returned frame, so
    the caller's index arithmetic over the manifest stays valid. Pairs that
    cannot be completed -- their partner was dropped, or the pair would straddle
    a boundary -- are left where they were rather than being forced in.
    """
    pid = ep_manifest["_pair_id"].to_numpy()
    if (pid >= 0).sum() < 2:
        return ep_manifest

    # group rows by pair id, keeping each group's rows together in random order
    order = np.arange(len(ep_manifest))
    groups: dict[int, list[int]] = {}
    for pos, p in enumerate(pid):
        if p >= 0:
            groups.setdefault(int(p), []).append(pos)
    # only genuine pairs; a lone synthesised row (partner absent) is not one
    pairs = [g for g in groups.values() if len(g) >= 2]
    if not pairs:
        return ep_manifest
    rng = np.random.default_rng(0xC0FFEE)
    rng.shuffle(pairs)
    paired_pos = [pos for g in pairs for pos in g[:2]]
    paired_pos = np.array(paired_pos, dtype=np.int64)

    # Lay the pairs out evenly across the frame, two adjacent slots each, so
    # both members of a pair always fall inside one batch and every batch that
    # can hold one does. Everything else keeps its relative order after them.
    #
    # Even spacing rather than front-loading: 1000 pairs among 21000 rows is
    # under 5% of the data, so packing them into the first few batches leaves
    # most of the epoch training on the classification term alone -- measured at
    # 90% of batches with no pair, against 9% when the pairs are spread. The
    # stride of two is load-bearing: a pair occupies consecutive slots, so pair
    # `k` within its batch starts at `2 * k`.
    rest = np.setdiff1d(order, paired_pos, assume_unique=False)
    n_pairs = len(paired_pos) // 2
    n_batches = len(ep_manifest) // batch_size
    if n_batches < 1:
        return ep_manifest
    # One pair per batch where the counts allow, capped at half a batch so the
    # classification term always has the rest of the batch to work against.
    per_batch = max(1, min(batch_size // 2,
                           int(np.ceil(n_pairs / n_batches))))
    step = max(1, n_batches // int(np.ceil(n_pairs / per_batch)))
    slots: list[int] = []
    placed = 0
    for bi in range(0, n_batches, step):
        if placed >= n_pairs:
            break
        base = bi * batch_size
        take = min(per_batch, n_pairs - placed)
        if base + 2 * take > len(ep_manifest):
            break
        for k in range(take):
            slots.extend([base + 2 * k, base + 2 * k + 1])
        placed += take
    slots = np.array(slots, dtype=np.int64)[: len(paired_pos)]

    out = np.empty(len(ep_manifest), dtype=np.int64)
    out[slots] = paired_pos[: len(slots)]
    taken = np.zeros(len(ep_manifest), dtype=bool)
    taken[slots] = True
    out[~taken] = rest[: int((~taken).sum())]
    return ep_manifest.iloc[out].reset_index(drop=True)


def _train_manifest(limit: int, seed: int) -> pd.DataFrame:
    m = pd.read_parquet(os.path.join(MANIFEST_DIR, "split_train.parquet"))
    if os.environ.get("RSI_STRICT_TRAIN_ROWS") and limit != len(m):
        raise ValueError("adapter rows must equal the frozen training manifest")
    if limit and limit < len(m):
        m = m.sample(n=limit, random_state=seed)
    # Same ordering as `features.extract`, so rows line up elementwise with the
    # cached splits if anything ever needs to compare them.
    return m.sort_values(["leaf", "shard", "idx"]).reset_index(drop=True)


class AdaptBatch:
    """What a program's ``adapt_loss`` is handed for one training batch.

    The fields exist because of what the literature actually needs. Of 130
    knowledge entries that require backbone adaptation, 44 describe a
    contrastive or paired objective, 37 a plain cross-entropy, 6 a
    reconstruction or distillation term, and 1 a domain-invariance penalty. A
    signature of ``(pooled, y)`` covers the 37 and nothing else, which would
    make a T2 search a sweep over LoRA rank and learning rate -- precisely the
    parameter-variant candidate SKILL.md rejects.

    So:

      ``pooled``   (B, D) the backbone's pooled output, as at T0.
      ``patch``    (B, N, D) patch tokens, or None if the backbone did not
                   return them. 34 entries read spatial structure and cannot be
                   written against a pooled vector.
      ``images``   (B, 3, H, W) the normalised input, for reconstruction and
                   distillation terms that need the pixels back.
      ``y``        (B,) labels.
      ``groups``   (B,) generator family for fakes, source leaf for reals --
                   the handle a domain-invariance penalty needs.
      ``pair_id``  (B,) equal for a synthesised pseudo-fake and the real it was
                   built from, -1 elsewhere. A contrastive loss needs to know
                   *which* rows form a pair, which ``groups`` does not say.
    """

    __slots__ = ("pooled", "patch", "images", "y", "groups", "pair_id")

    def __init__(self, pooled, patch, images, y, groups, pair_id):
        self.pooled = pooled
        self.patch = patch
        self.images = images
        self.y = y
        self.groups = groups
        self.pair_id = pair_id


def preflight_adapt_loss(program, batch, head):
    """Check real feature slices before training, without changing program/RNG state."""
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=[batch.pooled.device.index] if batch.pooled.is_cuda else []):
            trial = copy.deepcopy(program)
            trial_head = copy.deepcopy(head)
            for n in [1, min(21, len(batch.y)), len(batch.y), len(batch.y)]:
                trial_head.zero_grad(set_to_none=True)
                probe = AdaptBatch(
                    pooled=batch.pooled[:n].detach().clone().requires_grad_(True),
                    patch=None if batch.patch is None else batch.patch[:n].detach().clone().requires_grad_(True),
                    images=batch.images[:n].detach().clone(), y=batch.y[:n].clone(),
                    groups=batch.groups[:n].copy(), pair_id=batch.pair_id[:n].copy())
                loss = trial.adapt_loss(probe, trial_head)
                if loss.ndim != 0 or not torch.isfinite(loss) or not loss.requires_grad:
                    raise ValueError("adapt_loss must return a finite differentiable scalar")
                loss.backward()
    except Exception as exc:
        raise ValueError(f"adapt_loss preflight failed at batch size {n}: {exc}; "
                         "derive dimensions from batch.y.shape[0] and handle unpaired/singleton batches") from exc
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def default_adapt_loss(batch: "AdaptBatch", head) -> "torch.Tensor":
    """Binary cross-entropy on the pooled feature. The fallback, not the rule."""
    import torch.nn.functional as F

    return F.binary_cross_entropy_with_logits(
        head(batch.pooled.float()).squeeze(-1), batch.y.float())


def adapt_backbone(program, plan: dict, backbone: str, seed: int,
                   device: str, workers: int = 10, budget=None):
    """Fit LoRA adapters under the program's objective.

    The head fitted here is thrown away. It exists to give the adapters a
    gradient; the program fits its own head afterwards on the re-extracted
    features, exactly as it would at T0. Keeping the two separate is what lets a
    T2 program still be a program rather than a training script.

    A program overrides ``adapt_loss(batch, head)`` to change what the adapters
    are trained towards. Not overriding it is a documented operating point --
    plain BCE -- and makes a T2 program the null against which a different
    objective is measured.
    """
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    bb = load_backbone(backbone, device=device)
    mod = _backbone_module(bb)

    cfg = LoraConfig(r=int(plan["r"]), lora_alpha=float(plan["alpha"]),
                     lora_dropout=float(plan["dropout"]),
                     target_modules=list(plan["targets"]), bias="none")
    mod = get_peft_model(mod, cfg)
    trainable = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    total = sum(p.numel() for p in mod.parameters())
    print(f"  [t2] LoRA r={plan['r']} on {plan['targets']}: "
          f"{trainable/1e6:.2f}M trainable / {total/1e6:.0f}M "
          f"({100*trainable/total:.3f}%)", flush=True)

    manifest = _train_manifest(int(plan["rows"]), seed)

    # A T2 program may also declare a synth_plan; the pairs it builds are what a
    # contrastive objective keys on, and skipping it here would have made
    # `pair_id` empty in every batch while the loss quietly fell back to its
    # classification term.
    from harness.t1 import _run_synth_plan

    if "_pair_id" not in manifest.columns:
        manifest = manifest.copy()
        manifest["_pair_id"] = -1
    extra = _run_synth_plan(program, manifest, budget, seed) if budget else None
    if extra is not None:
        manifest = pd.concat([manifest, extra], ignore_index=True)
        # `_run_synth_plan` tags each synthesised row with the index of the real
        # it was built from, but leaves that real row's own `_pair_id` at -1.
        # Pairing is therefore never satisfied: every pair id has exactly one
        # member, the contrastive term's `>= 2` guard fails on every batch, and
        # the arm trains as plain BCE no matter what it declares. Measured
        # directly -- 1000 pair ids, group-size histogram {1: 1000}.
        #
        # The T1 path never noticed because nothing downstream of it reads
        # `_pair_id`; it exists for objectives like this one.
        src = extra["_pair_id"].to_numpy()
        valid = (src >= 0) & (src < len(manifest) - len(extra))
        manifest.loc[src[valid], "_pair_id"] = src[valid]
        manifest = manifest.assign(_synth=manifest.get("_synth"))
        print(f"  [t2] synth plan added {len(extra)} pseudo-fakes "
              f"({int(valid.sum())} reals paired)", flush=True)
    if "_synth" not in manifest.columns:
        manifest = manifest.assign(_synth=None)

    op = getattr(program, "train_image_op", None)

    mean = torch.tensor(bb.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(bb.std, device=device).view(1, 3, 1, 1)
    head = torch.nn.Linear(bb.dim, 1).to(device)
    params = [p for p in mod.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=float(plan["lr"]))

    loss_fn = getattr(program, "adapt_loss", None)
    custom = (loss_fn is not None
              and getattr(loss_fn, "__func__", None)
              is not DetectorProgram.adapt_loss)
    print(f"  [t2] objective: {'program.adapt_loss' if custom else 'default BCE'}",
          flush=True)

    # Patch tokens are only requested when the objective asks for them: keeping
    # (B, N, D) alive through the backward pass costs several GiB at bs 32, and
    # a BCE objective never looks at it.
    want_patch = bool(getattr(program, "adapt_needs_patch", False))
    mod.train()
    t0 = time.time()
    rng = np.random.default_rng(seed)
    preflight_done = False
    for ep in range(int(plan["epochs"])):
        # Shuffled by permuting the manifest and reading it in order, not by
        # DataLoader(shuffle=True). The loss needs each row's group and pair id,
        # and a shuffling loader hands back batches whose positions no longer
        # correspond to manifest rows -- which would have silently paired every
        # image with someone else's identity.
        perm = rng.permutation(len(manifest))
        ep_manifest = manifest.iloc[perm].reset_index(drop=True)
        # Keep the two members of a pair in one batch.
        #
        # With a thousand synthesised rows among twenty thousand, the chance
        # that a given batch of 32 happens to contain both halves of a pair is
        # small -- measured at 54% of batches containing fewer than two paired
        # rows, and 82% at batch size 16. The contrastive term cannot fire on
        # those batches at all, so the objective declared in the program is only
        # intermittently the objective being trained, which is how the earlier
        # comparison at this batch size produced two arms identical to four
        # decimal places. Reordering rows so a pair sits adjacent inside a batch
        # makes the term fire in every batch that holds any pair.
        ep_manifest = _pair_adjacent(ep_manifest, int(plan["batch_size"]))
        gen_all = ep_manifest["generator"].to_numpy(dtype=object)
        pair_all = ep_manifest["_pair_id"].to_numpy()
        # The program's own view. This always used the native crop, so a program
        # declaring resize224 had its adapters trained on one preprocessing and
        # its head fitted and scored on another.
        _v = tuple(getattr(program, "views", ("raw",)))[0]
        ds = OpCropSet(ep_manifest, crop=CROP, root=MDS_AIGI_ROOT,
                       variant="native", image_op=op, seed=seed,
                       downscale=CROP_VIEWS.get(_v, 1),
                       resize_short=RESIZE_VIEWS.get(_v, 0))
        dl = DataLoader(ds, batch_size=int(plan["batch_size"]),
                        num_workers=workers, shuffle=False, pin_memory=True,
                        prefetch_factor=4 if workers else None, drop_last=not bool(os.environ.get("RSI_STRICT_TRAIN_ROWS")))
        seen, agg, row0 = 0, 0.0, 0
        for x, y, ok in dl:
            n = len(y)
            idx = np.arange(row0, row0 + n)
            row0 += n
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()
            keep = ok.to(device).bool()
            if os.environ.get("RSI_STRICT_TRAIN_ROWS") and not bool(keep.all()):
                raise ValueError("adaptation dropped a frozen training row")
            if keep.sum() == 0:
                continue
            kc = keep.cpu().numpy()
            x, y = x[keep], y[keep]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xn = (GPU_VIEWS.get(_v, lambda t: t)(x) - mean) / std
                pooled = bb.forward(xn)
                # `is not None`, not `hasattr`: the field always exists now, so
                # hasattr would call it on backbones that do not implement it.
                patch = None
                if want_patch:
                    if bb.patch_forward is None:
                        raise RuntimeError(
                            "adapt_needs_patch is set but backbone "
                            f"{bb.name!r} has no patch_forward")
                    patch = bb.patch_forward(xn)
                batch = AdaptBatch(pooled=pooled, patch=patch, images=xn, y=y,
                                   groups=gen_all[idx][kc], pair_id=pair_all[idx][kc])
                if custom and not preflight_done:
                    preflight_adapt_loss(program, batch, head)
                    preflight_done = True
                    print("  [gate] adaptation loss batch-size preflight passed", flush=True)
                loss = loss_fn(batch, head) if custom else default_adapt_loss(batch, head)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            seen += len(y); agg += float(loss.detach()) * len(y)
            if budget is not None:
                budget.check_wall()
        print(f"  [t2] epoch {ep+1}/{plan['epochs']}  n={seen}  "
              f"loss={agg/max(seen,1):.4f}  {time.time()-t0:.0f}s", flush=True)

        if seen == 0:
            # An epoch that saw no valid row is not a slow epoch, it is a broken
            # one, and it previously ran to completion and saved an adapter. The
            # numbers downstream would have described an untrained model.
            raise RuntimeError(
                f"epoch {ep+1} trained on 0 rows of {len(ep_manifest)}: every "
                "batch was masked out. Check the manifest's validity and the "
                "synthesis column before trusting anything below this point.")
    # A program whose objective has a data-dependent branch reports how often
    # that branch fell through. `baseline_lora_paired` returning its
    # classification term alone is correct for an unpaired batch and wrong for
    # every batch, and the two are indistinguishable from the loss curve.
    n_unpaired = getattr(program, "_unpaired_batches", None)
    if n_unpaired:
        print(f"  [t2] WARNING: the objective took its fallback path in "
              f"{n_unpaired} batches", flush=True)

    mod.eval().requires_grad_(False)
    # Return the PeftModel wrapper, not the module reachable from the closure.
    # PEFT injects its layers into the base module in place -- which is why
    # bb.forward already produces adapted features -- but only the wrapper knows
    # it is an adapter. save_pretrained on the base module writes a full 1.7 GB
    # checkpoint with no adapter_config.json, and loading it back fails with
    # "Can't find 'adapter_config.json'".
    return bb, mod, manifest, time.time() - t0


def extract_with(bb, manifest: pd.DataFrame, views: tuple[str, ...],
                 device: str, image_op=None, seed: int = 0,
                 batch_size: int = 64, workers: int = 10,
                 variant: str = "native", shard: int = 0,
                 n_shards: int = 1) -> FeatureBundle:
    """Run one manifest through an already-adapted backbone, one pass per view.

    ``variant`` selects a re-encoding (jpeg_q75, webp_q80, ...) so the T2 path can
    rebuild dev's format variants too. Without it the format gap would be
    computed against frozen-encoded images while the scores came from the adapted
    backbone, and the gap is one of the fields a promotion decision reads.
    """
    mean = torch.tensor(bb.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(bb.std, device=device).view(1, 3, 1, 1)
    out, ok_all, y_all = {}, None, None
    from harness import feature_cache
    model_key = getattr(bb, "cache_identity", None)
    if getattr(image_op, "__func__", None) is DetectorProgram.train_image_op:
        image_op = None
    cache_keys = {}
    if model_key and image_op is None and not manifest.get("_synth", pd.Series(dtype=object)).notna().any():
        mk = feature_cache.manifest_key(manifest)
        cache_keys = {v: feature_cache.key(model_key, mk, v, variant) for v in views}
        for view, ck in cache_keys.items():
            cached = feature_cache.load(ck)
            if cached is not None:
                out[view], v_ok, y_all = cached
                ok_all = v_ok if ok_all is None else (ok_all & v_ok)
                print(f"  [extract] cache hit variant={variant} view={view} n={len(manifest)}", flush=True)
    # Views with the same pixel crop share decoding and host-to-device copies.
    # Custom operations keep their previous per-view call order.
    groups = {}
    for view in views:
        if view in out:
            continue
        key = (CROP_VIEWS.get(view, 1), RESIZE_VIEWS.get(view, 0),
               view if image_op is not None else "")
        groups.setdefault(key, []).append(view)
    for (downscale, resize_short, _), group in groups.items():
        started = time.monotonic()
        print(f"  [extract] start variant={variant} views={group} n={len(manifest)}", flush=True)
        ds = OpCropSet(manifest, crop=CROP, root=MDS_AIGI_ROOT, variant=variant,
                       downscale=downscale, resize_short=resize_short,
                       image_op=image_op, seed=seed)
        feats, oks, ys = {v: [] for v in group}, [], []
        done, last_report = 0, started
        with ExitStack() as pixel_context:
            if image_op is None and model_key:
                from harness.pixel_cache import dataset as cached_pixels
                ds = pixel_context.enter_context(cached_pixels(ds, manifest, CROP, variant,
                                                               downscale, resize_short))
            dl = DataLoader(ds, batch_size=batch_size, num_workers=workers,
                            shuffle=False, pin_memory=True,
                            prefetch_factor=4 if workers else None)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for x, y, ok in dl:
                    valid = ok.numpy().astype(bool)
                    # Preserve positions until the per-view masks intersect.
                    x = x[ok.bool()].to(device, non_blocking=True)
                    for view in group:
                        batch = np.zeros((len(ok), bb.dim), dtype=np.float32)
                        if valid.any():
                            gv = GPU_VIEWS.get(view, lambda t: t)
                            batch[valid] = bb.forward((gv(x.clone()) - mean) / std).float().cpu().numpy()
                        feats[view].append(batch)
                    oks.append(ok.numpy()); ys.append(y.numpy())
                    done += len(ok)
                    if time.monotonic() - last_report >= 30:
                        print(f"  [extract] variant={variant} views={group} rows={done}/{len(manifest)}", flush=True)
                        last_report = time.monotonic()
        for view in group:
            out[view] = np.concatenate(feats[view])
        v_ok = np.concatenate(oks).astype(bool)
        ok_all = v_ok if ok_all is None else (ok_all & v_ok)
        y_all = np.concatenate(ys)
        for view in group:
            if view in cache_keys:
                feature_cache.save(cache_keys[view], out[view], v_ok, y_all)
        print(f"  [extract] done views={group} valid={int(v_ok.sum())}/{len(v_ok)} "
              f"wall={time.monotonic()-started:.1f}s", flush=True)

    m = ok_all
    # An extraction that decoded nothing is a defect, not a result. Every one of
    # the eleven held-out collections came back with zero valid rows the first
    # time this ran -- the dataset read `image_path`, the L3 manifest carries
    # `path`, so all 40k rows took the except branch and returned ok=0. The
    # empty bundles scored nan, `xdev_joint` averaged over an empty list and
    # returned nan, and four arms reported `OK` after 37 minutes each. Nothing
    # raised. Refusing here costs one clear error instead of a table of nans
    # that has to be traced back through three modules.
    n_ok = int(m.sum())
    if os.environ.get("RSI_STRICT_TRAIN_ROWS") and "_synth" in manifest:
        base_rows = ~manifest["_synth"].map(lambda x: isinstance(x, str) and bool(x)).to_numpy()
        if not m[base_rows].all():
            raise ValueError("adapted extraction dropped frozen base training rows")
    if n_ok == 0:
        raise RuntimeError(
            f"extract_with decoded 0 of {len(manifest)} rows. The manifest "
            f"addresses images by {'image_path' if 'image_path' in manifest.columns else 'path'!r}; "
            f"check that the column exists and the files are readable."
        )
    if n_ok < 0.5 * len(manifest):
        print(f"  [extract] WARNING: only {n_ok}/{len(manifest)} rows decoded",
              flush=True)

    # `leaf` is the MDS source shard and only exists on the training pool. The
    # evaluation manifests address images by `path` and have no leaf at all, so
    # reaching for it raised KeyError the first time a T2 candidate tried to
    # re-extract the held-out layer. Falling back to the generator name keeps
    # `groups` populated -- it is the cluster-bootstrap key, so it must not be
    # empty -- and for an evaluation set the benchmark is the honest stand-in.
    if "leaf" in manifest.columns:
        real_group = manifest["leaf"].to_numpy(dtype=object)[m]
    else:
        real_group = np.array([f"real:{b}" for b in
                               manifest["benchmark"].to_numpy(dtype=object)[m]],
                              dtype=object)

    # `fmt`, `width` and `height` are the shortcut-audit columns. The training
    # manifest carries them; the L3 manifest, cut from the benchmark manifests,
    # carries only path/label/generator/benchmark. Reading them unconditionally
    # raised KeyError on every held-out re-extraction, which is where the two
    # completed smoke arms died after 1944 seconds of real work.
    #
    # Probing the files here would cost 40k stat-and-open calls per candidate,
    # so the columns are filled with a sentinel instead. The audit that consumes
    # them treats "NA"/0 as uncomputable and reports it as such rather than as a
    # passing check -- an absent shortcut null must not read as a clean one.
    n = int(m.sum())
    if "fmt" in manifest.columns:
        fmt = manifest["fmt"].to_numpy(dtype=object)[m]
        width = manifest["width"].to_numpy()[m]
        height = manifest["height"].to_numpy()[m]
    else:
        fmt = np.full(n, "NA", dtype=object)
        width = np.zeros(n, dtype=int)
        height = np.zeros(n, dtype=int)

    bundle = FeatureBundle(
        F=out.get("raw", out[views[0]])[m], y=y_all[m],
        groups=np.where(y_all[m] == 1,
                        manifest["generator"].to_numpy(dtype=object)[m],
                        real_group),
        generator=manifest["generator"].to_numpy(dtype=object)[m],
        fmt=fmt,
        width=width,
        height=height,
        backbone=f"{bb.name}+lora",
        views={v: out[v][m] for v in views},
    )
    bundle.row_ids = np.flatnonzero(m)
    return bundle
