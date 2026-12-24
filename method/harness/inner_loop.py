"""Running one candidate: load once, fit, score every variant, gate.

The tier system is the part of Meta-Harness that had to be invented rather than
ported. Its inner loop is API calls, so a candidate costs roughly what any other
candidate costs. Here a candidate costs anywhere from 1.5 GPU-seconds to 2.5
GPU-hours depending on what it touches, so the loop meters that and routes
accordingly:

    T0  cached frozen features only           ~12 s   default
    T1  rewrites its own training images      ~13 m   for mechanisms T0 cannot express
    T2  trains LoRA adapters and re-extracts all evaluated features

T0 works because the feature caches are loaded once per run and reused across
every candidate — the expensive part of a candidate is the backbone pass, and
that has already happened.

T1 pays that cost again, once per candidate, to apply the program's own
``train_image_op`` before the backbone. Only the *training* side is rebuilt:
dev, the format variants and the cross-source sets stay on the same caches every
T0 candidate is scored on, which is what lets a T1 row sit in the same archive
and be compared without an asterisk. The paired gate is skipped for T1, because
the reference would be fitted on different training rows and the comparison
would no longer be paired.

T2 uses a fixed reference cohort, a paired collection-level joint-score gate,
and independent head refits before metrics. Its adapters are saved with the head.
"""

from __future__ import annotations

import os
import copy
import hashlib
import time
import traceback
from dataclasses import dataclass, field
from typing import Type

import numpy as np

from harness.budget import Budget, BudgetExceeded
from harness.evaluate import Result, evaluate
from harness.features import ALL_VIEWS
from harness.gates import Verdict, held_out_paired_gate
from harness.torch_heads import pick_device
from programs.detector_program import DetectorProgram, FeatureBundle, ProgramContext

FEATS_DIR = "data/feats"

#: Tiers this harness can actually score. Read by `families.capabilities` so the
#: proposer's family cards flip from BLOCKED to usable the moment a tier lands,
#: rather than when someone remembers to edit a note. Getting that wrong has a
#: history here: the cards told sessions not to propose whole families for the
#: same reason an earlier index quoted a frontier 25 iterations stale.
IMPLEMENTED_TIERS = ("T0", "T1", "T2")

#: How far a score may move between batch compositions before the program is
#: rejected. Not zero: a program may legitimately sum in a different order across
#: batches and land a few ulps apart in float32.
#:
#: Raised from 1e-6 on 2026-09-15. cand_i6_s1_0 measured exactly 0 in one run and
#: 1.049e-06 in the next -- the same program, rejected by a re-run. That is float
#: nondeterminism, not batch dependence, and a gate that fires on it throws away
#: honest candidates. Real rankers sit at 0.010-0.019, so 1e-5 still leaves three
#: orders of magnitude of separation and nothing real lives in the gap.
BATCH_SHIFT_LIMIT = 1e-5

# Variants the dev set is scored on. "native" is required; the rest define the
# format-robustness axis.
DEV_VARIANTS = ("native", "jpeg_q95", "jpeg_q75", "jpeg_q50", "webp_q80")


@dataclass
class Workspace:
    """Feature caches for one backbone, loaded once and shared by every candidate.

    Bundles are built per *view set* rather than once for all views, because the
    views do not cover the same rows. Giving every program the intersection of
    everything would charge a raw-only program for rows that ``scale_half``
    happens to drop, which moves its score and breaks comparability with the
    archive. So each distinct view set gets its own bundle, cached on first use.
    """

    backbone: str
    train: FeatureBundle
    dev: dict[str, FeatureBundle] = field(default_factory=dict)
    available: tuple[str, ...] = ("raw",)
    _paths: dict = field(default_factory=dict, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)
    _baselines: dict = field(default_factory=dict, repr=False)
    _xdev_paths: dict = field(default_factory=dict, repr=False)
    _xdev_cache: dict = field(default_factory=dict, repr=False)
    _xdev_manifest: str = field(default="", repr=False)
    #: A second held-out manifest whose collections are post-processing arms of
    #: one content pool rather than independent benchmarks. Kept separate from
    #: `_xdev_manifest` because the two are named differently -- L3 rows become
    #: `L3-<benchmark>` and these keep their own `R-<arm>` names, which is what
    #: `evaluate.Result` groups on.
    _robust_manifest: str = field(default="", repr=False)
    excluded_collections: tuple[str, ...] = ()

    @classmethod
    def load(
        cls,
        backbone: str,
        feats_dir: str = FEATS_DIR,
        variants: tuple[str, ...] = DEV_VARIANTS,
        views: tuple[str, ...] = ALL_VIEWS,
        xdev_dir: str = "",
        warm: bool = True,
        excluded_collections: tuple[str, ...] = (),
        robustness_manifest: str = "",
    ) -> "Workspace":
        """Index whichever caches exist, and build the raw-only bundles eagerly.

        The candidate list comes from ``features.ALL_VIEWS`` rather than a
        literal, because it was a literal once: three views were implemented and
        extracted, twelve caches were written, and none were ever loaded because
        nothing added them here. Deriving the list means implementing a
        transform is enough to make it loadable.

        Views are discovered rather than required. Extraction of a new view takes
        an hour, so a run started before it finishes should use what is there and
        say so, not fail.
        """

        def paths_for(split: str, variant: str = "native") -> dict[str, str]:
            vsuffix = "" if variant == "native" else f"__{variant}"
            found = {}
            for v in views:
                prefix = "" if v == "raw" else f"__{v}"
                p = f"{feats_dir}/{split}__{backbone}{prefix}{vsuffix}.npz"
                if os.path.exists(p):
                    found[v] = p
            return found

        paths = {"train": paths_for("split_train")}
        for variant in variants:
            paths[f"dev:{variant}"] = paths_for("split_dev", variant)

        if "raw" not in paths["train"] or "raw" not in paths.get("dev:native", {}):
            raise FileNotFoundError(f"no raw train/dev cache for {backbone}")

        # A view is usable if it exists for train *and* for the native dev split.
        # The format variants are a separate axis on their own extraction
        # schedule; requiring the full cross product here would collapse the view
        # set to raw the moment one combination was missing.
        available = tuple(sorted(set(paths["train"]) & set(paths["dev:native"])))

        # Cross-source dev sets, discovered by filename rather than configured:
        # xdev_<SetName>__<backbone>[__<view>].npz
        #
        # ``xdev_dir`` moves that discovery outside the workspace. It is the
        # whole of the L3 isolation: the sets the search is graded on live at
        # the validation subsets dir (outside the agent workspace), and `proposer/tools.py:_resolve` refuses
        # every path outside the workspace, so `read_file`, `run_python` and
        # `list_dir` stop reaching them simultaneously and without a new
        # mechanism. When it is set, the two in-workspace sets are dropped
        # rather than merged — the audit measured the proposer reading them 135
        # times while they were the promotion criterion, so keeping them would
        # leave the contaminated signal in the average that decides promotion.
        xdev: dict[str, dict[str, str]] = {}
        import glob as _glob
        scan_dir = xdev_dir or feats_dir
        for fp in sorted(_glob.glob(f"{scan_dir}/xdev_*__{backbone}*.npz")):
            stem = os.path.basename(fp)[: -len(".npz")]
            head, _, rest = stem.partition(f"__{backbone}")
            set_name = head[len("xdev_"):]
            if set_name.removeprefix("L3-") in excluded_collections:
                continue
            view = rest.lstrip("_") or "raw"
            if view in views:
                xdev.setdefault(set_name, {})[view] = fp
        if xdev_dir and not xdev:
            raise FileNotFoundError(
                f"xdev_dir={xdev_dir} holds no xdev_*__{backbone}*.npz. "
                "Refusing to fall back to the in-workspace sets: a run that "
                "silently reverts to agent-visible validation is worse than a "
                "run that does not start."
            )

        ws = cls(
            backbone=backbone,
            train=FeatureBundle.from_views({"raw": paths["train"]["raw"]}, backbone),
            dev={
                v.split(":", 1)[1]: FeatureBundle.from_views({"raw": p["raw"]}, backbone)
                for v, p in paths.items()
                if v.startswith("dev:") and "raw" in p
            },
            available=available,
            _paths=paths,
            _xdev_paths=xdev,
            _xdev_manifest=os.path.join(xdev_dir, "L3_manifest.parquet") if xdev_dir else "",
            _robust_manifest=robustness_manifest,
            excluded_collections=tuple(excluded_collections),
        )
        print(f"  [workspace] views available: {list(available)}")
        if xdev:
            print(f"  [workspace] cross-source dev: "
                  f"{ {k: sorted(v) for k, v in xdev.items()} }")
        ws._cache[("raw",)] = (ws.train, ws.dev)
        if warm:
            ws.warm()
        return ws

    def bundles_for(
        self, views: tuple[str, ...]
    ) -> tuple[FeatureBundle, dict[str, FeatureBundle]]:
        """Train and dev bundles masked to the intersection of exactly ``views``.

        Raises if a requested view has no cache, rather than quietly handing back
        a bundle that lacks it — a program that asked for a reconstruction and
        silently got only the raw features would report a number for a mechanism
        it never ran.
        """
        key = tuple(sorted(set(views) | {"raw"}))
        if key in self._cache:
            return self._cache[key]

        missing = [v for v in key if v not in self.available]
        if missing:
            raise KeyError(
                f"views {missing} are not cached for {self.backbone}; "
                f"available: {list(self.available)}"
            )

        train = FeatureBundle.from_views(
            {v: self._paths["train"][v] for v in key}, self.backbone
        )
        dev: dict[str, FeatureBundle] = {}
        for name, p in self._paths.items():
            if not name.startswith("dev:"):
                continue
            variant = name.split(":", 1)[1]
            if not all(v in p for v in key):
                # This variant has not been extracted for every requested view,
                # so it cannot score this program. Omitted rather than filled in.
                continue
            dev[variant] = FeatureBundle.from_views(
                {v: p[v] for v in key}, self.backbone
            )
        if "native" not in dev:
            raise KeyError(f"native dev split lacks one of {key}")

        train.tensors()
        for b in dev.values():
            b.tensors()
        self._cache[key] = (train, dev)
        return train, dev

    def context(self, seed: int = 0) -> ProgramContext:
        return ProgramContext(backbone=self.backbone, dim=self.train.dim, seed=seed)

    def xdev_for(self, views: tuple[str, ...]) -> dict[str, FeatureBundle]:
        """Cross-source dev sets, masked to ``views``.

        These are the agent-visible out-of-distribution splits. They exist
        because the in-distribution dev has only three held-out generator
        families, and a search that optimises against three families for long
        enough will fit them rather than the task. A cross-source score is the
        cheapest way to notice that happening while it is still fixable.

        Sets are independent of each other and of the in-distribution dev: each
        has its own rows, its own generators, and its own validity mask.
        """
        key = tuple(sorted(set(views) | {"raw"}))
        if key in self._xdev_cache:
            return self._xdev_cache[key]

        out: dict[str, FeatureBundle] = {}
        for name, per_view in sorted(self._xdev_paths.items()):
            if name.removeprefix("L3-") in self.excluded_collections:
                continue
            if not all(v in per_view for v in key):
                continue
            out[name] = FeatureBundle.from_views(
                {v: per_view[v] for v in key}, self.backbone
            )
            out[name].tensors()
        self._xdev_cache[key] = out
        return out

    def baseline_scores_for(self, baseline_cls, views, seed: int = 0):
        """Reference scores fitted on the same row set the candidate will use.

        Cached per view set: the baseline is refitted once per distinct bundle,
        not once per candidate. The reference itself reads only ``raw`` — it is
        the bar a new mechanism has to clear — but it is *fitted and scored on
        the candidate's rows*, which is what makes the paired test valid when the
        candidate's views drop images the baseline would have kept.
        """
        key = tuple(sorted(set(views) | {"raw"}))
        if key not in self._baselines:
            train, dev = self.bundles_for(key)
            program = baseline_cls(ProgramContext(self.backbone, train.dim, seed))
            program.fit(train)
            self._baselines[key] = program.score(dev["native"])
        return self._baselines[key]

    def reextract_dev(self, bb, views: tuple[str, ...], device: str,
                      variants=None) -> dict:
        """Dev bundles through an adapted backbone, one entry per variant.

        Called only from the T2 path. Adapting the backbone invalidates every
        cached feature at once, so dev, the format variants and the held-out
        layer all have to be recomputed; this is what makes a T2 row
        incomparable to a T0 one, and why the row is marked `backbone_adapted`
        rather than left to be remembered.

        The valiant-looking alternative is to reuse the frozen cache and skip
        this. That would compare a program scored on one representation against
        a threshold fitted on another, and the resulting numbers would look
        ordinary while measuring nothing.
        """
        from harness.t1 import MANIFEST_DIR
        from harness.t2 import extract_with

        key = tuple(sorted(set(views) | {"raw"}))
        out: dict[str, FeatureBundle] = {}
        import pandas as _pd
        m = _pd.read_parquet(os.path.join(MANIFEST_DIR, "split_dev.parquet"))
        m = m.sort_values(["leaf", "shard", "idx"]).reset_index(drop=True)
        for name, p in sorted(self._paths.items()):
            if not name.startswith("dev:"):
                continue
            variant = name.split(":", 1)[1]
            if variants is not None and variant not in variants:
                continue
            # One manifest for every variant. A format variant is a re-encoding,
            # not a different set of images, so it is threaded through the
            # dataset rather than selected by which manifest is read.
            out[variant] = extract_with(bb, m, key, device, variant=variant)
        return out

    def reextract_xdev(self, bb, views: tuple[str, ...], device: str,
                       shard: int = 0, n_shards: int = 1) -> dict:
        """Held-out collections through an adapted backbone.

        Reads L3_manifest.parquet rather than the frozen npz caches: those carry
        no image path, which is the whole reason the held-out layer had to be
        rebuilt from manifests before T2 could be scored on it at all.
        """
        from harness.t2 import extract_with

        key = tuple(sorted(set(views) | {"raw"}))
        l3m = self._xdev_manifest
        if not l3m:
            from harness.session import experiment
            if experiment():
                raise ValueError("prepared experiments require an explicit trusted evaluation manifest")
            l3m = os.environ.get("RSI_L3_MANIFEST", "eval_output/subsets/L3_manifest.parquet")
        if not os.path.exists(l3m):
            raise FileNotFoundError(
                f"{l3m} is missing; T2 cannot be scored on the held-out layer "
                "without it. Run scripts/build_l3_manifest.py first."
            )
        import pandas as _pd
        # (manifest, name prefix). The robustness arms carry their own prefix in
        # the manifest, so they are named verbatim; L3 rows are prefixed here.
        # Both go through the same adapted backbone in one pass, because scoring
        # an arm on frozen features while the benchmarks are adapted would make
        # the robustness term a measurement of a different model.
        sources = [(l3m, "L3-")]
        if self._robust_manifest:
            if not os.path.exists(self._robust_manifest):
                raise FileNotFoundError(
                    f"{self._robust_manifest} is missing; the robustness arms carry "
                    "the objective's robustness term and cannot be silently dropped. "
                    "Run scripts/build_robustness_suite.py first."
                )
            sources.append((self._robust_manifest, ""))

        entries = []
        for path, prefix in sources:
            man = _pd.read_parquet(path)
            for b in sorted(set(man["l3_benchmark"].tolist())
                            - set(self.excluded_collections)):
                entries.append((prefix + str(b), man, b))

        out: dict[str, FeatureBundle] = {}
        for k, (name, man, b) in enumerate(entries):
            if k % n_shards != shard:
                continue
            sub = man[man["l3_benchmark"] == b].reset_index(drop=True)
            out[name] = extract_with(bb, sub, key, device)
        return out

    def warm(self) -> None:
        """Upload the raw bundles to the GPU once, up front.

        Without this the first candidate of a run pays for all the transfers and
        looks seconds slower than its successors, which is exactly the kind of
        artefact that shows up in a cost-versus-score curve as a mechanism
        effect. Other view sets are uploaded when first requested, so a run whose
        programs never touch them does not pay for them.
        """
        self.train.tensors()
        for bundle in self.dev.values():
            bundle.tensors()


@dataclass
class RunRecord:
    """What the outer loop records for one candidate, success or failure."""

    name: str
    ok: bool
    tier: str
    wall_seconds: float
    result: Result | None = None
    verdict: Verdict | None = None
    error: str = ""
    duplicate_of: str = ""
    #: Hash of the native-dev score vector, carried out so the caller can apply
    #: dedup where the shared registry lives. Scoring happens in worker
    #: processes now, and a registry copied into a worker would call duplicates
    #: by a different rule depending on which candidate finished first.
    fingerprint: str = ""

    def to_dict(self) -> dict:
        d: dict = {
            "name": self.name,
            "ok": self.ok,
            "tier": self.tier,
            "wall_seconds": round(self.wall_seconds, 2),
        }
        if self.result is not None:
            d["result"] = self.result.to_dict()
        if self.verdict is not None:
            d["verdict"] = self.verdict.to_dict()
        if self.duplicate_of:
            d["duplicate_of"] = self.duplicate_of
        if self.fingerprint:
            d["fingerprint"] = self.fingerprint
        if self.error:
            d["error"] = self.error
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunRecord":
        """Rebuild from ``to_dict``, for a record that crossed a process.

        Candidates are scored in worker processes so each one owns a GPU, and
        JSON is the boundary. Every field the promotion rule reads has to
        survive it -- a record that arrives with `result=None` scores as a
        failure, and one whose `xdev_joint` is dropped cannot be compared.
        """
        from harness.evaluate import Result
        from harness.gates import Verdict

        return cls(
            name=d["name"],
            ok=bool(d["ok"]),
            tier=d.get("tier", "T0"),
            wall_seconds=float(d.get("wall_seconds", 0.0)),
            result=(Result.from_dict(d["result"]) if d.get("result") else None),
            verdict=(Verdict.from_dict(d["verdict"]) if d.get("verdict") else None),
            error=d.get("error", ""),
            duplicate_of=d.get("duplicate_of", ""),
            fingerprint=d.get("fingerprint", ""),
        )


def score_fingerprint(scores: np.ndarray) -> str:
    """A hash of the finite dev score vector, preserving calibration differences.

    Two sessions in one iteration produced programs with different class names,
    different docstrings, and mathematically identical features — both computed
    [raw, raw - vae_rec, raw - scale_half] and fed a linear head. Their AUROC
    matched to four decimals because they *were* the same program, and the
    frontier was credited twice for one idea.

    Ranking alone does not capture the fixed-threshold behavior now reported
    alongside AUROC. Use exact scores as a conservative duplicate criterion.
    """
    import hashlib

    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite scores")
    return hashlib.sha256(scores.tobytes()).hexdigest()[:16]


def checked_scores(program, bundle):
    from harness.evaluate import score_array
    return score_array(program.score(bundle), len(bundle))


def check_refit(program, twin, bundles):
    for bundle in bundles:
        shift = float(np.max(np.abs(checked_scores(program, bundle) -
                                    checked_scores(twin, bundle))))
        if shift >= 1e-9:
            raise ValueError(f"NONDETERMINISTIC REFIT: score shift {shift:.6g} >= 1e-9")


def support_digest(bundle):
    ids = getattr(bundle, "row_ids", None)
    if ids is None:
        raise ValueError("evaluation support has no row identities")
    import json
    h = hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes())
    for field in ("y", "groups", "generator", "fmt", "width", "height"):
        h.update(json.dumps(np.asarray(getattr(bundle, field)).tolist(),
                            ensure_ascii=True, separators=(",", ":")).encode())
    return h.hexdigest()


def label_leak_shift(program, bundle, seed: int = 0) -> float:
    """How far a program's scores move when the scored set's labels are permuted.

    A fitted detector is a function of features. ``score(bundle)`` is handed the
    whole ``FeatureBundle`` for convenience, and a bundle carries ``y``, so a
    program *can* read the answer to the question it is being asked. One did:
    from iteration 13 onward the lineage scaled each row's displacement blocks
    by a per-class vector selected with ``y > 0.5`` — the row's own true label —
    and the search then spent seventeen iterations amplifying it, because it was
    rewarded every time. Archived AUC climbed 0.9899 to 0.9998 while the honest
    score fell 0.9802 to 0.7815. The two curves diverged in the archive for four
    hours and nothing noticed, because every check compared a candidate against
    other candidates that were cheating the same way.

    Permutation is the test that cannot be fooled by reading the source: it
    needs no knowledge of *how* a program might cheat, only that a clean one
    returns bit-identical scores when the labels change and nothing else does.
    It costs one extra ``score()`` call, which at T0 is milliseconds.

    Returns the maximum absolute score shift; 0.0 means clean.
    """
    y_orig = bundle.y.copy()
    rng = np.random.default_rng(seed)
    s_true = checked_scores(program, bundle)
    bundle.y = y_orig[rng.permutation(len(y_orig))]
    # The GPU tensor cache is keyed by (device, view) and holds the labels, so
    # without dropping it the program is handed the originals and every program
    # looks clean.
    bundle._gpu.clear()
    try:
        s_perm = checked_scores(program, bundle)
    finally:
        bundle.y = y_orig
        bundle._gpu.clear()
    return float(np.abs(s_true - s_perm).max())


def batch_invariance_shift(program, bundle, seed: int = 0) -> float:
    """How much a row's score changes when it is scored beside different rows.

    A detector is a function of one image. This one was not: the frontier at
    iteration 61 returns fractional ranks *within the batch it is handed*
    (``(argsort position + 0.5) / len``), so an image's score depends on what
    else happened to be in the call. AUROC never noticed, because it reads only
    the within-set ordering and a rank transform preserves it exactly — so
    sixty-one iterations of optimising AUROC applied no pressure at all toward a
    score that means something on its own.

    The cost surfaced the moment balanced accuracy was asked for. At a frozen
    threshold, "0.5069" on a rank is "the top 49.3% of this batch", so the
    number is set by the benchmark's real/fake ratio rather than by the
    detector — on Synthbuster (1,000 real, 9,000 fake) it is meaningless. A
    rank-pooling program cannot enter a balanced-accuracy table at all.

    Same shape of test as ``label_leak_shift``: score the same rows twice in two
    different batch compositions and require the answers to agree. It needs no
    knowledge of how a program might be batch-dependent, only the invariant that
    a fitted detector scores an image the same way every time.

    Returns the maximum absolute shift; 0.0 means well-formed.
    """
    rng = np.random.default_rng(seed)
    n = len(bundle)
    if n < 4:
        return 0.0
    s_full = checked_scores(program, bundle)
    keep = np.zeros(n, dtype=bool)
    keep[rng.permutation(n)[: max(2, n // 2)]] = True
    s_half = checked_scores(program, bundle.subset(keep))
    return float(np.abs(s_full[keep] - s_half).max())


def align_reference(bundle, key, reference):
    """Keep the fixed reference cohort, rejecting lost or reordered identities."""
    ids = np.asarray(getattr(bundle, "row_ids", []), dtype=np.int64)
    required = np.asarray(reference["row_ids"][key], dtype=np.int64)
    if len(ids) != len(bundle) or len(np.unique(ids)) != len(ids):
        raise ValueError("SUPPORT MISMATCH: missing or duplicate row identities")
    locations = {int(v): i for i, v in enumerate(ids)}
    if any(int(v) not in locations for v in required):
        raise ValueError("SUPPORT MISMATCH: candidate lost reference rows")
    aligned = bundle.subset(np.array([locations[int(v)] for v in required], dtype=int))
    if support_digest(aligned) != reference["support"][key]:
        raise ValueError("SUPPORT MISMATCH: reference labels or groups changed")
    return aligned


def run_candidate(
    name: str,
    program_cls: Type[DetectorProgram],
    ws: Workspace,
    seed: int = 0,
    baseline_cls: Type[DetectorProgram] | None = None,
    seen_fingerprints: dict | None = None,
    t1_limit: int = 0,
    state_dir: str = "",
    gate_batch: bool = True,
    reference_dir: str = "",
    make_reference: bool = False,
    common_eval: bool = False,
    feedback_collections: tuple = (),
) -> RunRecord:
    """Fit and score one candidate. Never raises — a broken program is a datum.

    A candidate that crashes is recorded with its traceback rather than killing
    the iteration, because the proposer needs to see what it broke in order not
    to break it again. That feedback is worth more than the candidate was.

    ``baseline_cls`` is a class, not a precomputed score vector, and that matters.
    Views do not cover the same rows: a program using ``scale_half`` is evaluated
    on 4,060 dev images where a raw-only one gets 4,444. Comparing a candidate's
    scores against a baseline fitted on a different row set is not a paired test,
    and an earlier version of this function silently skipped the gate whenever
    the lengths disagreed — which meant the single best result of a run arrived
    with no statistical check at all. Re-fitting the baseline on the candidate's
    own bundles keeps every comparison paired.
    """
    tier = getattr(program_cls, "tier", "T0")
    t0 = time.time()
    # Initialised before the try: assigned inside it, but read by the failure
    # paths below, and an UnboundLocalError there would replace a recorded
    # failure with a crash.
    fingerprint = ""

    if tier not in IMPLEMENTED_TIERS:
        return RunRecord(
            name=name,
            ok=False,
            tier=tier,
            wall_seconds=0.0,
            error=(
                f"tier {tier} is declared but not implemented; "
                f"{', '.join(IMPLEMENTED_TIERS)} run today. "
                "Scoring it on cached features would report a number the "
                "program did not earn."
            ),
        )

    try:
        reference = None
        if common_eval and reference_dir and not make_reference:
            from pathlib import Path
            import json
            reference = json.loads((Path(reference_dir) / "reference.json").read_text())
        # Each program is scored on exactly the views it declared, so a raw-only
        # program keeps the full split and stays comparable to the archive while
        # a view-using one pays only for the rows its own views drop.
        want = tuple(getattr(program_cls, "views", ("raw",)))
        train, dev = ((ws.train, ws.dev) if tier == "T2" else ws.bundles_for(want))

        budget = Budget(tier=tier)
        ctx = ProgramContext(ws.backbone, train.dim, seed)
        ctx.budget = budget
        program = program_cls(ctx)
        from harness.session import experiment
        frozen_experiment = experiment()
        if frozen_experiment and not frozen_experiment["spec"]["capabilities"]["synth"]:
            budget.synth_quota = 0

        # Set only by the T2 path. Everything else scores against the frozen
        # cross-source sets, which is correct for them: a T0 or T1 candidate
        # learns nothing that would invalidate a cached feature.
        xdev_bundles: dict | None = None

        if tier == "T2":
            # Adapting the backbone invalidates every cached feature at once, so
            # train, dev, the five format variants and the twelve held-out
            # collections are all extracted again through the adapted model.
            # That is why a T2 row is not comparable to a T0 or T1 row and is
            # marked `backbone_adapted` rather than left to be remembered.
            from harness.t2 import adapt_backbone, extract_with, normalise_plan

            plan = normalise_plan(getattr(program, "lora_plan", None))
            extract_started = time.time()
            # `budget=` is not optional here. Without it adapt_backbone skips
            # `_run_synth_plan` entirely, so a program declaring one gets no
            # synthesised rows: `pair_id` stays -1 for every row, the contrastive
            # term finds nothing to pair and falls back to its classification
            # term, and the arm trains identically to plain BCE. baseline_lora_
            # paired and baseline_lora_probe produced the same loss to four
            # decimal places (0.0727) for exactly this reason.
            from harness.adapter_cache import adapt as cached_adapt
            bb_a, _peft, tr_manifest, t2_wall = cached_adapt(
                program, plan, backbone=ws.backbone, seed=seed,
                device=pick_device(), budget=budget,
            )
            if ws.backbone == "dinov3_h16":
                from harness.feature_cache import adapter_identity
                bb_a.cache_identity = adapter_identity(bb_a, _peft)
            program._gpu_seconds += t2_wall
            budget.check_wall()
            if state_dir:
                adapter_dir = os.path.join(state_dir, name + "_adapter")
                os.makedirs(adapter_dir, exist_ok=True)
                _peft.save_pretrained(adapter_dir)
            train_views = tuple(dict.fromkeys((*want, "raw")))
            train = extract_with(bb_a, tr_manifest, train_views, pick_device(),
                                 image_op=getattr(program, "train_image_op", None),
                                 seed=seed)
            dev = ws.reextract_dev(bb_a, want, pick_device(), variants=("native",))
            # Assigned to the caller's binding, not to a local. It was a local
            # called `xdev_adapted` and nothing ever read it, so a T2 candidate
            # was ranked against the frozen cross-source sets while its own
            # features came from the adapted backbone -- a comparison across two
            # representations, which is the one thing the T2 path exists to
            # avoid.
            budget.check_wall()
        elif tier == "T1":
            # The training bundle is rebuilt from pixels with the program's own
            # image op; `dev` stays exactly the cached bundle every T0 candidate
            # is scored on. That asymmetry is the point — it is what lets a T1
            # row sit in the same archive as a T0 row without an asterisk.
            from harness.t1 import build_t1_train

            train, t1_wall = build_t1_train(
                program, want, backbone=ws.backbone, limit=t1_limit, seed=seed,
                budget=budget,
            )
            program._gpu_seconds += t1_wall
            budget.check_wall()

        if common_eval:
            # All tiers use the same manifests, crop implementation, row IDs and
            # collection gate. Frozen features are reused across T0/T1 workers.
            if tier != "T2":
                from harness.features import load_backbone
                from harness.feature_cache import adapter_identity
                bb_a = load_backbone(ws.backbone, device=pick_device())
                bb_a.cache_identity = adapter_identity(bb_a)
                dev = ws.reextract_dev(bb_a, want, pick_device(), variants=("native",))
            if reference is not None:
                dev = {k: align_reference(v, "dev:" + k, reference) for k, v in dev.items()}

        twin = copy.deepcopy(program)
        program.fit(train)
        twin.fit(train)
        check_refit(program, twin, (train, dev["native"]))
        print("  [gate] deterministic refit passed", flush=True)
        # Checked after fit rather than inside it: a program's own loop is not
        # interruptible from here, so the limit catches the overrun at the first
        # boundary instead of pretending to pre-empt it. Iteration 61's T1
        # candidate ran 3,402 GPU-seconds with nothing watching.
        budget.check_wall()

        # Checked before anything is scored, because a leaking program's every
        # other number is meaningless and archiving it invites the next session
        # to build on it — which is exactly how this went unnoticed for
        # seventeen iterations.
        shift = label_leak_shift(program, dev["native"], seed=seed)
        if shift > 1e-9:
            return RunRecord(
                name=name,
                ok=False,
                tier=tier,
                wall_seconds=time.time() - t0,
                error=(
                    f"LABEL LEAK: score() output moved by {shift:.4g} when the "
                    f"scored set's labels were permuted, so it is reading `y` "
                    f"from the bundle it is scoring rather than only features. "
                    f"A fitted program must be a function of features alone: "
                    f"anything fitted per class (scales, offsets, calibration) "
                    f"must be selected by a prediction, never by `bundle.y`. "
                    f"Fit such quantities on train and apply them class-"
                    f"agnostically at score time."
                ),
            )

        # And then the second invariant, for the same reason and with the same
        # shape. A fitted detector's opinion about one image must not depend on
        # which other images accompany it.
        #
        # This was recorded rather than gated until 2026-09-15, on the argument
        # that batch dependence is not dishonest the way label reading is — a
        # ranker's AUROC is genuine. Re-scoring the archive settled it: every
        # evolved candidate tested, back to iteration 11, shifts by 0.010-0.019,
        # while both hand-written baselines shift by exactly 0. The search
        # converges on within-batch ranks whenever it is allowed to, because
        # AUROC is invariant to exactly this and so applies no pressure against
        # it — and a rank has no balanced accuracy at a frozen threshold, which
        # is what the benchmark table is made of. Recording it did not stop
        # sixty-one iterations of it, so it is a gate.
        # ``gate_batch=False`` is for audits, which need the *measurement* and
        # would get a rejection instead. Re-scoring the archive is exactly that
        # case: every archived candidate predates the gate, and turning them all
        # into one-line errors would answer a question nobody asked.
        bshift = batch_invariance_shift(program, dev["native"], seed=seed)
        if gate_batch and bshift > BATCH_SHIFT_LIMIT:
            return RunRecord(
                name=name,
                ok=False,
                tier=tier,
                wall_seconds=time.time() - t0,
                error=(
                    f"BATCH DEPENDENCE: score() moved by {bshift:.4g} when the "
                    f"same rows were scored in a different batch composition, so "
                    f"the output is a rank within the batch rather than a score "
                    f"for the image. Its AUROC is real but its balanced accuracy "
                    f"at any fixed threshold is set by the evaluated set's class "
                    f"ratio, not by the detector. Anything using argsort, a "
                    f"quantile of the current batch, or a per-batch "
                    f"normalisation will do this — compute those statistics on "
                    f"train, freeze them, and apply them at score time."
                ),
            )

        if tier == "T2" or common_eval:
            print("  [stage] cheap gates passed; extracting remaining evaluation views", flush=True)
            dev.update(ws.reextract_dev(bb_a, want, pick_device(),
                                        variants=DEV_VARIANTS[1:]))
            xdev_bundles = ws.reextract_xdev(bb_a, want, pick_device())
            if reference is not None:
                dev = {k: align_reference(v, "dev:" + k, reference) for k, v in dev.items()}
                xdev_bundles = {k: align_reference(v, "xdev:" + k, reference)
                               for k, v in xdev_bundles.items()}
            if tier == "T2":
                program._gpu_seconds += time.time() - extract_started - t2_wall
            budget.check_wall()
            for bundle in [*dev.values(), *xdev_bundles.values()]:
                check_refit(program, twin, (bundle,))
                if label_leak_shift(program, bundle, seed) > 1e-9:
                    raise ValueError("LABEL LEAK on an evaluation variant")
                if batch_invariance_shift(program, bundle, seed) > BATCH_SHIFT_LIMIT:
                    raise ValueError("BATCH DEPENDENCE on an evaluation variant")

        if (tier == "T2" or common_eval) and reference_dir:
            from pathlib import Path
            import json
            support = {"dev:" + k: support_digest(v) for k, v in dev.items()}
            support.update({"xdev:" + k: support_digest(v) for k, v in xdev_bundles.items()})
            rp = Path(reference_dir)
            if not make_reference:
                reference = json.loads((rp / "reference.json").read_text())
                if reference["support"] != support:
                    raise ValueError("SUPPORT MISMATCH: views changed the reference evaluation rows; no metrics emitted")

        result = evaluate(program, dev, train=train,
                          cross_source=(xdev_bundles if xdev_bundles is not None
                                        else ws.xdev_for(want)),
                          feedback_collections=tuple(feedback_collections))
        # Recorded, not gated. A batch-dependent program is not cheating the way
        # a label-reading one is — its AUROC is honest — but its balanced
        # accuracy is not interpretable, so the number travels with the warning
        # attached rather than being silently averaged into a table.
        result.batch_shift = bshift
        result.cost.update(budget.to_dict())
        result.cost["refit_shift"] = 0.0
        result.cost["gpu_seconds_meter"] = "wall proxy including CPU and IO; not GPU active time"
        result.views = list(train.view_names)
        result.n_train = len(train)

        # Persist the fitted state next to the archive row. The interface for
        # this existed from the start and was never called: at T0 a candidate
        # cost 12 GPU-seconds, so re-fitting looked cheaper than managing
        # checkpoints. That reasoning expired — candidates now run 200-500
        # GPU-seconds and one T1 took 3,402 — but the real cost was never time.
        # Nothing forces `fit` to be deterministic, so without a saved state
        # "the model we evaluated" and "the model we selected" can silently
        # differ, and the archived score belongs to the second one.
        if state_dir:
            try:
                os.makedirs(state_dir, exist_ok=True)
                with open(os.path.join(state_dir, f"{name}.json"), "w") as fh:
                    fh.write(program.get_state())
            except Exception as exc:  # noqa: BLE001
                # A program with an unserialisable state still gets scored; the
                # checkpoint is a convenience, not a precondition.
                print(f"  [state] {name}: not saved ({type(exc).__name__})",
                      flush=True)

        native_scores_for_fp = program.score(dev["native"])
        fp = score_fingerprint(native_scores_for_fp)
        fingerprint = fp
        duplicate_of = ""
        if seen_fingerprints is not None:
            duplicate_of = seen_fingerprints.get(fp, "")
            if not duplicate_of:
                seen_fingerprints[fp] = name

        verdict = None
        if (tier == "T2" or common_eval) and reference_dir:
            from harness.process_queue import atomic_json
            if make_reference:
                rp.mkdir(parents=True, exist_ok=True)
                atomic_json(rp / "reference.json", {"support": support,
                            "cross_source": result.cross_source, "name": name,
                            "row_ids": {**{"dev:" + k: v.row_ids.tolist() for k, v in dev.items()},
                                        **{"xdev:" + k: v.row_ids.tolist() for k, v in xdev_bundles.items()}}})
            else:
                from harness.gates import collection_paired_gate
                verdict = collection_paired_gate(reference["cross_source"], result.cross_source, seed)
        if baseline_cls is not None and tier == "T0" and not common_eval:
            # Skipped for T1 on purpose. `baseline_scores_for` refits the
            # reference on the cached training rows; a T1 candidate learned from
            # rewritten pixels, so the two are no longer the same training set
            # and the comparison would not be paired. Recording no verdict is
            # honest; recording an unpaired one is the mistake this harness
            # already made once.
            native = dev["native"]
            base = ws.baseline_scores_for(baseline_cls, want, seed=seed)
            verdict = held_out_paired_gate(
                y=native.y,
                groups=native.groups,
                base_scores=base,
                cand_scores=program.score(native),
                seed=seed,
            )

        return RunRecord(
            name=name,
            ok=True,
            tier=tier,
            wall_seconds=time.time() - t0,
            result=result,
            verdict=verdict,
            duplicate_of=duplicate_of,
            fingerprint=fingerprint,
        )
    except BudgetExceeded as exc:
        # Distinguished from a crash: the program is not broken, it asked for
        # more than it was allotted. Recorded with the budget state so the
        # proposer sees which limit it hit.
        return RunRecord(
            name=name,
            ok=False,
            tier=tier,
            wall_seconds=time.time() - t0,
            error=f"BUDGET: {exc}",
        )
    except Exception:
        return RunRecord(
            name=name,
            ok=False,
            tier=tier,
            wall_seconds=time.time() - t0,
            error=traceback.format_exc(limit=6)[-1500:],
        )


def baseline_native_scores(
    program_cls: Type[DetectorProgram], ws: Workspace, seed: int = 0
) -> np.ndarray:
    """Deprecated: fit a reference program on the raw bundles and return its scores.

    Kept only for one-off diagnostics. The evolution loop must use
    ``Workspace.baseline_scores_for`` instead, so that the reference is fitted on
    the same rows as the candidate it is being compared against.
    """
    return ws.baseline_scores_for(program_cls, ("raw",), seed=seed)
