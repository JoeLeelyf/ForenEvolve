"""The evolved artifact: a program that turns frozen features into a fake score.

This is the domain's answer to Meta-Harness's ``MemorySystem``. The mapping:

    MemorySystem.predict(input) -> (answer, meta)   ->  DetectorProgram.score(bundle)
    MemorySystem.learn_from_batch(results)          ->  DetectorProgram.fit(bundle)
    MemorySystem.get_state / set_state              ->  same
    MemorySystem.get_context_length()               ->  DetectorProgram.get_cost()

The last one is the substantive change. Meta-Harness meters a harness in
characters injected per query because its inner loop is API calls. Here the
inner loop is GPU work, so the meter is GPU-seconds and peak memory, and the
tier a program declares decides how much of the budget it is allowed to spend.

What a program may change: which samples it trains on and how they are weighted,
how features are combined or projected, the head architecture, the objective,
the optimiser and schedule. What it may not change: the backbone (frozen, and
identical across programs so that gains are attributable), the evaluator, the
splits, or the sealed set.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

TIERS = ("T0", "T1", "T2")


@dataclass
class FeatureBundle:
    """One cached backbone pass over a manifest, already masked to valid rows.

    ``groups`` is what any honest split has to respect. For fakes it is the
    generator family; for reals it is the source leaf. Splitting on samples
    instead of groups is the difference between 0.883 and 0.687 AUC on this
    data, so the harness never hands a program an ungrouped split.
    """

    F: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    generator: np.ndarray
    fmt: np.ndarray
    width: np.ndarray
    height: np.ndarray
    backbone: str = ""
    views: dict = field(default_factory=dict)
    _gpu: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        # ``F`` stays the raw view so that programs written before views existed
        # keep working unchanged.
        self.views.setdefault("raw", self.F)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def dim(self) -> int:
        return int(self.F.shape[1])

    @property
    def view_names(self) -> list[str]:
        return sorted(self.views)

    def view(self, name: str) -> np.ndarray:
        """One named view's features.

        The set of views is the action space of the cheap tier. With one pooled
        vector a program can only propose a new head; with several it can
        express what the published lines actually differ in —

            raw - vae_rec       the DDA / DIRE / DRCT reconstruction residual
            highpass            the NPR / FreqNet / SAFE trace band
            raw vs scale_half   scale consistency, which is what the measured
                                scale gap is asking about
        """
        if name not in self.views:
            raise KeyError(
                f"view {name!r} is not cached for this run; available: {self.view_names}"
            )
        return self.views[name]

    def tensors(self, device: str | None = None, view: str = "raw") -> tuple:
        """One view's features and the labels as GPU tensors, uploaded once.

        Every T0 candidate reuses the same matrices, so the transfer is paid on
        the first program of a run and never again. This is what makes a head
        fit cost milliseconds instead of seconds — without it the inner loop
        runs on the CPU and the training cards sit idle.
        """
        from harness.torch_heads import as_tensor, pick_device

        dev = device or pick_device()
        key = (dev, view)
        if key not in self._gpu:
            import torch

            self._gpu[key] = (
                as_tensor(self.view(view), dev),
                torch.as_tensor(self.y, dtype=torch.float32, device=dev),
            )
        return self._gpu[key]

    def subset(self, mask: np.ndarray) -> "FeatureBundle":
        result = FeatureBundle(
            F=self.F[mask],
            y=self.y[mask],
            groups=self.groups[mask],
            generator=self.generator[mask],
            fmt=self.fmt[mask],
            width=self.width[mask],
            height=self.height[mask],
            backbone=self.backbone,
            views={k: v[mask] for k, v in self.views.items()},
        )
        if hasattr(self, "row_ids"):
            result.row_ids = self.row_ids[mask]
        return result

    @classmethod
    def from_npz(cls, path: str, backbone: str = "") -> "FeatureBundle":
        """Load a single-view cache. Kept for callers that only need ``raw``."""
        return cls.from_views({"raw": path}, backbone=backbone)

    @classmethod
    def from_views(cls, paths: dict, backbone: str = "") -> "FeatureBundle":
        """Load several view caches and align them.

        Every cache comes from the same manifest sorted the same way, so row i
        means the same image in all of them. The validity masks are *not* the
        same, though: a half-scale view needs twice the native short side, so it
        drops 13.4% of rows where the raw view drops 5.2%. Taking the
        intersection is what stops a program from silently comparing one image's
        raw features against another image's reconstruction.
        """
        if "raw" not in paths:
            raise ValueError("a 'raw' view is required")

        loaded = {name: np.load(p, allow_pickle=True) for name, p in paths.items()}
        lengths = {name: len(z["y"]) for name, z in loaded.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"view caches have different row counts: {lengths}")

        ok = np.ones(next(iter(lengths.values())), dtype=bool)
        for z in loaded.values():
            ok &= z["ok"].astype(bool)

        z = loaded["raw"]
        gen = z["generator"][ok]
        leaf = z["leaf"][ok]
        y = z["y"][ok]
        # Reals carry no generator identity ('laion' / 'pexels'), so they group by
        # source leaf instead. Either way one group never straddles a split.
        groups = np.where(y == 1, gen, np.char.add("real:", leaf.astype(str)))
        return cls(
            F=z["F"][ok],
            y=y,
            groups=groups,
            generator=gen,
            fmt=z["fmt"][ok],
            width=z["width"][ok],
            height=z["height"][ok],
            backbone=backbone or paths["raw"],
            views={name: zz["F"][ok] for name, zz in loaded.items()},
        )


@dataclass
class ProgramContext:
    """Everything a program is allowed to know about its run."""

    backbone: str
    dim: int
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    #: Set by the harness. Carries this candidate's wall-clock and synthesis
    #: allowance; see `harness/budget.py`. None outside a scored run.
    budget: Any = None

    def synthesise(self, images, method: str = "vae", depth: int = 1):
        """Build pseudo-fakes from real training images, against a quota.

        The operation the pairwise-alignment family is built on: DDA sends a
        real image through a VAE and re-compresses the result at that real's own
        JPEG quality, so the pair differs only by the generative round-trip.
        That needs no external fake dataset — the reals already here are enough —
        which is why this is a harness service rather than something a program
        has to bring data for.

        It is a service, and not a free one, for a reason. The same capability
        that makes the family expressible would let one candidate mirror the
        entire 37,231-image pool, or recurse — synthesise, then synthesise from
        the synthesised — and neither buys a better detector. The quota is
        checked here rather than trusted to the program, and exceeding it raises
        instead of silently clamping, because a program that asked for 10,000
        and quietly received 4,000 would report a number for a method it did
        not run.
        """
        if self.budget is None:
            raise RuntimeError(
                "synthesise() is only available inside a scored run; the "
                "harness attaches the budget."
            )
        self.budget.take_synth(len(images), depth=depth)
        fn = self.extra.get("synth_fn")
        if fn is None:
            raise RuntimeError("no synthesiser wired for this run")
        return fn(images, method=method)


class DetectorProgram(ABC):
    """Base class for every candidate the proposer writes.

    Subclasses must be importable with no side effects and must work from a
    cold start: ``score`` is called on a fresh instance in some diagnostics, so
    it has to degrade gracefully rather than raise when ``fit`` has not run.
    """

    #: Budget tier. "T0" reads cached features only and costs seconds. "T1" and
    #: "T2" need pixels and get queued against the GPU budget accordingly.
    tier: str = "T0"

    #: Which cached views this program reads. The harness masks the split to the
    #: intersection of exactly these views and no others.
    #:
    #: This has to be declared rather than discovered, because views do not
    #: cover the same rows — ``scale_half`` needs twice the native short side and
    #: drops 11.3% of train where ``raw`` drops 4.6%. Intersecting every view for
    #: every program would shrink the training set by 7% for programs that never
    #: touch the extra views, moving the baseline from 0.9488 to 0.9461 and
    #: making the archive incomparable to itself.
    views: tuple[str, ...] = ("raw",)

    def __init__(self, ctx: ProgramContext):
        self.ctx = ctx
        self._gpu_seconds = 0.0
        self._fitted = False

    @abstractmethod
    def fit(self, train: FeatureBundle) -> None:
        """Learn from the training bundle. Must set ``self._fitted``."""

    @abstractmethod
    def score(self, data: FeatureBundle) -> np.ndarray:
        """Return one score per row; higher means more likely to be generated.

        Scores are used for AUROC, so only the ordering matters — there is no
        requirement to be calibrated, and no threshold should be baked in.
        """

    def get_state(self) -> str:
        """JSON-serialisable state for checkpointing. Override if stateful."""
        return json.dumps({"fitted": self._fitted})

    # ── T1: pixels ──────────────────────────────────────────────────────────
    #
    # A T0 program reads a feature cache that every candidate shares, so the
    # only thing it can change is what happens *after* the backbone. Everything
    # the field does before the backbone — re-encode at a chosen quality,
    # resample, blur, build a pseudo-fake — is invisible from there. 146 of 422
    # knowledge entries describe exactly those operations.
    #
    # T1 opens that by letting a program rewrite its own training images. The
    # restriction that makes it affordable *and* honest is that it rewrites only
    # the training side: evaluation keeps reading the same cached features every
    # T0 candidate is scored on. So a T1 candidate costs one training extraction
    # (minutes, not seconds) and is still directly comparable to the archive,
    # because the thing it is measured on did not move.

    #: Pseudo-fakes this program wants built from its own training reals.
    #:
    #: Declared rather than called, and the difference is what keeps it
    #: affordable. A program that invoked a generator inside `train_image_op`
    #: would pay per image with no way for the harness to see the total coming;
    #: a declaration is a plan the harness can price, cap and log before a single
    #: image is touched.
    #:
    #:     synth_plan = [{"method": "vae", "n": 800},
    #:                   {"method": "upsample_sim", "n": 2000}]
    #:
    #: Quota is charged in weighted units (`harness/generators.COST_UNITS`): the
    #: VAE costs four per image, the signal-processing operators one. A candidate
    #: that wants the expensive generator therefore gets a quarter of the
    #: samples, which is the cost structure doing the steering rather than a
    #: paragraph of instructions.
    #:
    #: Every pseudo-fake is labelled fake and carries the source real's own
    #: container and dimensions, so the pair differs only by the operator — the
    #: property the whole pairwise-alignment family is built on.
    synth_plan: list = []

    def train_image_op(self, im: "Any", rng: "Any") -> "Any":
        """Rewrite one TRAINING image before it is cropped and encoded.

        Receives and returns a PIL image, full size, before cropping — which is
        where the literature's operations actually live (AlignedForensics
        resamples the whole image, then crops). ``rng`` is a seeded
        ``numpy.random.Generator``; use it for anything stochastic so a run
        replays.

        Never called on anything that is scored. That is not a convention to be
        careful about, it is structural: the harness only routes training rows
        through this method, so an augmentation cannot leak into evaluation even
        if a program tries.

        Default is identity, which makes a T1 program with no override exactly
        equal to its T0 twin — a useful null to keep.
        """
        return im

    # ── T2: what the backbone is adapted towards ────────────────────────────
    #
    # Hardcoding the objective would make a T2 candidate a sweep over LoRA rank
    # and learning rate, which is the parameter-variant candidate the proposer
    # is told not to write. The counts say how much it would cost: of 130
    # knowledge entries needing backbone adaptation, only 37 are plain
    # cross-entropy. 44 want a contrastive or paired term, 6 a reconstruction or
    # distillation term, 1 a domain-invariance penalty -- and none of those can
    # be written against a fixed loss.

    #: LoRA configuration, declared so the harness can price and cap it before
    #: the first image is touched. See `harness/t2.DEFAULT_PLAN` for the fields
    #: and the ceilings; an over-budget plan is refused, not clamped.
    lora_plan: dict = {}

    #: Set True if `adapt_loss` reads `batch.patch`. Off by default because
    #: keeping (B, N, D) alive through the backward pass costs several GiB at
    #: batch size 32, and an objective that never reads it should not pay.
    adapt_needs_patch: bool = False

    def adapt_loss(self, batch, head):
        """Scalar loss for one batch, during backbone adaptation. T2 only.

        ``batch`` carries ``pooled`` (B, D), ``patch`` (B, N, D) or None,
        ``images`` (B, 3, H, W) normalised, ``y``, ``groups`` — generator family
        for fakes and source leaf for reals — and ``pair_id``, which is equal for
        a synthesised pseudo-fake and the real it was built from and -1
        elsewhere. ``groups`` says which family a row belongs to; ``pair_id``
        says which rows are the *same image* on both sides of an operator, and a
        contrastive objective needs the second.

        ``head`` is a throwaway linear layer the harness fits alongside the
        adapters. It exists to give them a gradient and is discarded afterwards;
        the program fits its own head on the re-extracted features.

        Not overriding this is a documented operating point, not an omission:
        plain BCE on the pooled feature is the null a different objective is
        measured against.
        """
        from harness.t2 import default_adapt_loss

        return default_adapt_loss(batch, head)

    def set_state(self, state: str) -> None:
        self._fitted = bool(json.loads(state).get("fitted", False))

    def get_cost(self) -> dict[str, float]:
        """What this program spent. The harness records it next to the score."""
        return {"gpu_seconds": round(self._gpu_seconds, 3), "tier": self.tier}

    # Convenience for subclasses that want their fit time metered.
    def _timed(self, fn, *a, **kw):
        t0 = time.time()
        out = fn(*a, **kw)
        self._gpu_seconds += time.time() - t0
        return out

    @classmethod
    def describe(cls) -> dict[str, Any]:
        return {
            "class": cls.__name__,
            "tier": cls.tier,
            "doc": (cls.__doc__ or "").strip().split("\n")[0],
        }
