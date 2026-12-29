"""Build a training bundle by rewriting the images first — the T1 tier.

T0 hands every candidate the same cached features, so a candidate can only
change what happens after the frozen backbone. This module is the other half:
it re-runs the backbone over the training manifest with a program's own
``train_image_op`` applied to each image, and returns a ``FeatureBundle`` in
exactly the shape ``fit`` already expects.

Two properties are deliberate.

**Only training moves.** Evaluation keeps reading the cached dev, format
variants and cross-source sets. That is what keeps a T1 candidate comparable to
the 134 archived T0 rows — the thing being measured did not change, only the
thing being learned from. It also means the cost is one extraction rather than
seven.

**The op runs before the crop.** Re-encoding, resampling and blurring are
whole-image operations in every paper that uses them; applying them to an
already-cropped 224 tile would be a different operation wearing the same name.
"""

from __future__ import annotations

import io
import os
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from harness.features import (
    RESIZE_VIEWS,
    CROP, CROP_VIEWS, GPU_VIEWS, MDS_AIGI_ROOT, NativeCropSet, load_backbone,
)
from harness.mds import ShardReader, load_index
from harness.torch_heads import pick_device
from programs.detector_program import DetectorProgram, FeatureBundle

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
MANIFEST_DIR = os.environ.get("RSI_MANIFEST_DIR", os.path.join(ROOT, "data", "manifests"))


class OpCropSet(NativeCropSet):
    """NativeCropSet with a program-supplied per-image operation.

    Subclassed rather than folded into the view registry because a view is a
    deterministic function cached once and shared by every candidate, while this
    is the candidate's own and may be stochastic. Caching it would be wrong, and
    the distinction is the reason T1 is a separate tier rather than more views.
    """

    def __init__(self, *a, image_op=None, seed: int = 0, **kw):
        super().__init__(*a, **kw)
        self.image_op = image_op
        self.seed = seed
        self._synth = (self.rows["_synth"].to_numpy()
                       if "_synth" in self.rows.columns else None)

    def __getitem__(self, i: int):
        if self.image_op is None:
            return super().__getitem__(i)
        row = self.rows.iloc[i]
        lab = int(row["label"])
        blank = torch.zeros(3, self.crop, self.crop)
        stage = "decode"
        try:
            # Two addressing schemes. The training pool is MDS shards reached by
            # (leaf, shard, idx); the evaluation benchmarks are loose files with a
            # `path`. Supporting only the first is why re-extracting the
            # held-out layer on an adapted backbone raised AttributeError the
            # first time it was attempted -- the mask-based re-extraction path
            # had never actually been run.
            if (isinstance(row.get("path"), str) and row.get("path")) or not isinstance(row.get("leaf"), str):
                im = Image.open(str(row["path"])).convert("RGB")
            else:
                rec = self._reader(row["leaf"], int(row["shard"])).sample(int(row["idx"]))
                im = Image.open(io.BytesIO(rec["image"])).convert("RGB")
            # Seeded per row, not per epoch: the same manifest row gets the same
            # draw on a re-run, so a candidate that looked good can be re-scored
            # and give the same answer.
            rng_i = np.random.default_rng((self.seed, i))
            # Synthesis first, then the program's own op — a pseudo-fake is a
            # training image like any other and should receive the same
            # augmentation, or the two classes would differ by the augmentation
            # as well as by the operator.
            # `isinstance(..., str)`, not truthiness. After a pd.concat the
            # non-synthesised rows carry NaN in this column, and float('nan') is
            # truthy -- so every real row was routed into synthesise_one with
            # the method name "nan", raised, and came back blank with ok=0. Two
            # epochs trained on zero rows and still wrote an adapter.
            meth = self._synth[i] if self._synth is not None else None
            stage = "synthesis"
            if isinstance(meth, str) and meth:
                from harness.generators import synthesise_one

                im = synthesise_one(im, meth, rng_i)
            stage = "train_image_op"
            im = self.image_op(im, rng_i)
            if not isinstance(im, Image.Image):
                raise TypeError(f"train_image_op returned {type(im).__name__}, "
                                "expected a PIL.Image")
            im = im.convert("RGB")
            if self.downscale > 1:
                im = im.resize((max(1, im.width // self.downscale),
                                max(1, im.height // self.downscale)),
                               Image.BICUBIC)
            # Mirrors NativeCropSet, whose __getitem__ this override replaces.
            if self.resize_short and min(im.size) != self.resize_short:
                s = self.resize_short / min(im.size)
                im = im.resize((max(self.resize_short, round(im.width * s)),
                                max(self.resize_short, round(im.height * s))),
                               Image.BICUBIC)
            w, h = im.size
            if min(w, h) < self.crop:
                return blank, lab, 0
            l, t = (w - self.crop) // 2, (h - self.crop) // 2
            im = im.crop((l, t, l + self.crop, t + self.crop))
            arr = np.asarray(im, dtype=np.uint8).copy()
            return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0, lab, 1
        except Exception as exc:  # noqa: BLE001
            if stage != "decode":
                raise RuntimeError(f"{stage} failed at training row {i}: {type(exc).__name__}: {exc}") from exc
            # Preserve existing handling of genuinely unreadable input images.
            return blank, lab, 0


def _run_synth_plan(program, manifest, budget, seed: int):
    """Execute a program's declared synthesis plan, under quota.

    Returns rows to append to the training manifest, each marked so the dataset
    knows to apply a generator rather than read the file as-is.

    Sampling is **stratified across the real rows**, not taken from the front of
    the manifest, because the manifest is sorted by shard and the first N rows
    are a handful of leaves. A pseudo-fake set drawn from four source leaves
    would teach the head those leaves rather than the operator's trace.
    """
    from harness.generators import COST_UNITS, METHODS

    plan = list(getattr(program, "synth_plan", []) or [])
    if not plan:
        return None
    reals = manifest[manifest["label"] == 0]
    if reals.empty:
        return None
    if "_pair_id" not in manifest.columns:
        manifest["_pair_id"] = manifest.index.to_numpy()
    rng = np.random.default_rng((seed, 0xC0FFEE))
    out = []
    for step in plan:
        method = str(step.get("method", ""))
        n = int(step.get("n", 0))
        if method not in METHODS:
            raise ValueError(f"unknown synth method {method!r}; choose from {METHODS}")
        if n <= 0:
            continue
        budget.take_synth(n * COST_UNITS[method], depth=1)
        pick = rng.choice(len(reals), size=min(n, len(reals)), replace=False)
        rows = reals.iloc[pick].copy()
        rows["label"] = 1
        rows["generator"] = f"synth:{method}"
        rows["_synth"] = method
        # The index of the real this was built from. A contrastive objective
        # needs to know which two rows are the same image on either side of the
        # operator; `generator` only says which family a row belongs to, and
        # every synthesised row shares one family by construction.
        #
        # The caller must also stamp this id onto the *real* row, which this
        # function cannot do -- it returns rows to append and does not own the
        # frame they are appended to. `adapt_backbone` does it. Without that
        # step every pair id has exactly one member and a pairing objective
        # silently degrades to its classification term.
        rows["_pair_id"] = reals.index.to_numpy()[pick]
        out.append(rows)
    if not out:
        return None
    return pd.concat(out, ignore_index=True)


def build_t1_train(
    program,
    views: tuple[str, ...],
    backbone: str = "dinov3_h16",
    manifest: pd.DataFrame | None = None,
    batch_size: int = 128,
    workers: int = 12,
    limit: int = 0,
    seed: int = 0,
    budget=None,
) -> tuple[FeatureBundle, float]:
    """Run the training manifest through ``program.train_image_op`` and extract.

    Returns the bundle and the wall seconds it cost, so the caller can meter the
    tier honestly rather than reporting the head-fit time as the price.
    """
    if manifest is None:
        manifest = pd.read_parquet(os.path.join(MANIFEST_DIR, "split_train.parquet"))
    if limit:
        manifest = manifest.sample(n=min(limit, len(manifest)), random_state=seed)
    # Same ordering as `features.extract`, so rows line up with the cached
    # caches elementwise if anything ever needs to compare them.
    manifest = manifest.sort_values(["leaf", "shard", "idx"]).reset_index(drop=True)

    # Whether the program actually overrode the hook. A T1 program that did not
    # is its own T0 twin, and saying so costs one comparison instead of a
    # full extraction that changes nothing.
    op = getattr(program, "train_image_op", None)
    identity = (
        op is None
        or getattr(op, "__func__", None) is DetectorProgram.train_image_op
    )

    # `pick_device`, never a bare "cuda". This process does not set
    # CUDA_VISIBLE_DEVICES, so "cuda" means cuda:0 — which is a card serving the
    # proposer, holding 74 GiB of vLLM weights. Every T1 candidate the loop has
    # produced so far died there on a 126 MiB allocation. The T0 path has always
    # gone through this function; the T1 path did not, and a smoke test run with
    # CUDA_VISIBLE_DEVICES=7 could not see the difference.
    device = pick_device()
    # The declared plan is priced and executed before any feature work starts,
    # so a candidate that over-asks fails immediately rather than after an hour
    # of extraction.
    work = manifest
    if budget is not None:
        extra = _run_synth_plan(program, manifest, budget, seed)
        if extra is not None:
            work = pd.concat([manifest, extra], ignore_index=True)
            print(f"  [t1] synth plan added {len(extra)} pseudo-fakes "
                  f"({budget.synth_used}/{budget.synth_quota} units used)",
                  flush=True)
    if "_synth" not in work.columns:
        work = work.assign(_synth=None)

    bb = load_backbone(backbone, device=device)
    mean = torch.tensor(bb.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(bb.std, device=device).view(1, 3, 1, 1)

    t0 = time.time()
    out: dict[str, np.ndarray] = {}
    ok_all: np.ndarray | None = None
    y_all: np.ndarray | None = None
    for view in views:
        ds = OpCropSet(
            work, crop=CROP, root=MDS_AIGI_ROOT, variant="native",
            downscale=CROP_VIEWS.get(view, 1),
            resize_short=RESIZE_VIEWS.get(view, 0),
            image_op=None if identity else op, seed=seed,
        )
        dl = DataLoader(ds, batch_size=batch_size, num_workers=workers,
                        shuffle=False, pin_memory=True,
                        prefetch_factor=4 if workers else None)
        gpu_view = GPU_VIEWS.get(view, lambda t: t)
        feats, oks, ys = [], [], []
        with torch.no_grad():
            for x, y, ok in dl:
                x = gpu_view(x.to(device, non_blocking=True))
                feats.append(bb.forward((x - mean) / std).float().cpu().numpy())
                oks.append(ok.numpy()); ys.append(y.numpy())
        out[view] = np.concatenate(feats)
        v_ok = np.concatenate(oks).astype(bool)
        ok_all = v_ok if ok_all is None else (ok_all & v_ok)
        y_all = np.concatenate(ys)
    wall = time.time() - t0

    # Metadata comes from ``work``, not ``manifest``. The dataset iterated
    # ``work``, which is ``manifest`` plus the synthesised rows, so the features
    # and the mask are 13,000 long where the manifest is 12,000 — indexing the
    # manifest with that mask raises, and had it silently broadcast instead it
    # would have paired every pseudo-fake with another image's generator, format
    # and dimensions. Any candidate declaring a `synth_plan` hit this, which is
    # every candidate the pairwise-alignment family would produce.
    m = ok_all
    if os.environ.get("RSI_STRICT_TRAIN_ROWS") and not m[:len(manifest)].all():
        raise ValueError("training image operation dropped frozen base training rows")
    bundle = FeatureBundle(
        F=out[views[0]][m],
        y=y_all[m],
        groups=np.where(
            y_all[m] == 1,
            work["generator"].to_numpy(dtype=object)[m],
            work["leaf"].to_numpy(dtype=object)[m],
        ),
        generator=work["generator"].to_numpy(dtype=object)[m],
        fmt=work["fmt"].to_numpy(dtype=object)[m],
        width=work["width"].to_numpy()[m],
        height=work["height"].to_numpy()[m],
        backbone=backbone,
        views={v: out[v][m] for v in views},
    )
    return bundle, wall
