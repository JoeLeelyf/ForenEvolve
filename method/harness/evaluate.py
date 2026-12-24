"""Scoring a DetectorProgram, with the nulls and the format axis built in.

Two things are deliberately not optional here.

**The nulls travel with the score.** Every result carries the format-only and
exact-size AUCs of the set it was measured on. On this data those are not
hypothetical: exact image dimensions alone reach held-out AUROC 0.9913, and
container type alone reached 0.8721 on the raw pool. A number reported without
them is not interpretable.

**Format robustness is a first-class objective, not a post-hoc check.** Under a
JPEG q95 unification of 39,219 images (2026-09-03), three published detectors
fell to chance — SAFE 0.4974, Effort-Chameleon 0.5023, AIDE-SD1.4 0.4691 —
while MIRROR held 0.9871. Stratified by the image's original container, MIRROR
spanned 0.9814/0.9797/0.9704 across JPEG/PNG/WEBP but DDA spanned
0.9131/0.9571, a 4.4 point gap. So a program is scored on every re-encode
variant, and the spread is reported next to the mean.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score

from programs.detector_program import DetectorProgram, FeatureBundle

# A program whose score is this close to a metadata-only classifier has not been
# shown to read pixels. Candidates above it do not enter the frontier.
NULL_MARGIN = 0.05

#: Minimum rows a held-out collection must retain before its score counts
#: toward `xdev_joint`. Views intersect their validity masks and `scale_half`
#: needs a short side of 448, so a program declaring it kept 107 of 4,000 rows
#: on one collection -- an AUROC with a standard error near 0.05 being averaged
#: as an equal with sets of 4,000, against promotion margins of 0.007. Set at a
#: quarter of the 4,000-row target: enough that the estimate means something,
#: loose enough that the two genuinely smaller collections (SynthWildX 1,782
#: and WildRF 2,503) still count in full.
XDEV_MIN_ROWS = 1000

#: Collections whose names start with this are post-processing arms of one
#: content pool, not independent benchmarks. They are averaged among themselves
#: before entering the objective, so a pool split into eight arms does not
#: outvote eight separate benchmarks -- one content pool of 1,640 images and 200
#: content IDs would otherwise carry half the objective and the search would fit
#: its reals.
ROBUSTNESS_PREFIX = "R-"

#: The undegraded arm of that pool. Retention is measured against it, so a
#: program that is uniformly bad scores badly on the objective but is not
#: additionally punished as non-robust.
ROBUSTNESS_REFERENCE = "R-d0"


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def shortcut_nulls_on(
    bundle: FeatureBundle, fit_on: FeatureBundle | None = None
) -> dict[str, float]:
    """Metadata-only AUCs for the evaluation set, oriented so >0.5 means a leak.

    ``fit_on`` matters more than it looks. The size null needs a (width, height)
    -> fake-rate map, and where that map is fitted changes what the number means:

      fit on the eval set   an oracle. It memorises the eval labels and reaches
                            0.999 here, which no deployed model could do. Useful
                            as an upper bound on how separable the *dataset* is,
                            useless as a bar for a detector to clear.
      fit on train          the real thing. This is the score a model that
                            learned nothing but image dimensions would actually
                            get on this eval set, so it is the bar.

    Passing ``fit_on=None`` returns the oracle form and is reported separately;
    the gate uses the train-fitted one.
    """
    y = bundle.y
    if len(np.unique(y)) < 2:
        return {"format_auc": float("nan"), "exact_size_auc": float("nan")}

    fmt_auc = _auc(y, (bundle.fmt != "JPEG").astype(int))

    source = fit_on if fit_on is not None else bundle
    rate: dict[tuple[int, int], float] = {}
    key_src = list(zip(source.width.tolist(), source.height.tolist()))
    sums: dict[tuple[int, int], list[int]] = {}
    for k, lab in zip(key_src, source.y.tolist()):
        a = sums.setdefault(k, [0, 0])
        a[0] += lab
        a[1] += 1
    prior = float(source.y.mean())
    for k, (s, n) in sums.items():
        rate[k] = s / n

    scores = np.array(
        [rate.get(k, prior) for k in zip(bundle.width.tolist(), bundle.height.tolist())]
    )
    size_auc = _auc(y, scores)
    seen = float(
        np.mean([k in rate for k in zip(bundle.width.tolist(), bundle.height.tolist())])
    )

    return {
        "format_auc": fmt_auc,
        "exact_size_auc": size_auc,
        "size_null_coverage": seen,
    }


def per_group_auc(
    bundle: FeatureBundle, scores: np.ndarray, min_positives: int = 20
) -> dict[str, float]:
    """AUROC for each fake generator, each against the full real pool.

    Sharing the reals across generators keeps the comparison paired: a
    generator's number moves only because its own fakes moved.
    """
    out: dict[str, float] = {}
    real = bundle.y == 0
    for g in sorted(set(bundle.generator[bundle.y == 1])):
        m = (bundle.generator == g) | real
        if int((bundle.generator == g).sum()) < min_positives:
            continue
        out[str(g)] = _auc(bundle.y[m], scores[m])
    return out


def fpr_at_tpr(y: np.ndarray, s: np.ndarray, tpr_target: float = 0.95) -> float:
    """False-positive rate on real images at a fixed detection rate.

    Reported because AUROC hides the operating point that actually matters when
    a detector runs against mostly-real traffic.
    """
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.quantile(pos, 1.0 - tpr_target)
    return float((neg >= thr).mean())


# Bucket edges on the source image's short side. The middle bucket is where the
# real and fake scale distributions actually overlap (fake median short side is
# 1024, real median 1242), so it is the one that matters: a program whose
# advantage is real should hold up there.
SCALE_BUCKETS = ((0, 512), (512, 1024), (1024, 2048), (2048, 10**6))


def score_array(scores, n: int) -> np.ndarray:
    """One score contract shared by preflight and every evaluation path."""
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError("score must return one finite value per row")
    return values


def balanced_accuracy(y: np.ndarray, s: np.ndarray, thr: float) -> float:
    """Balanced accuracy at a given operating threshold."""
    p = score_array(s, len(y)) >= thr
    if not (y == 1).any() or not (y == 0).any():
        return float("nan")
    return float((p[y == 1].mean() + (~p[y == 0]).mean()) / 2)


def fit_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """The operating point, chosen on the *training* scores and then frozen.

    Fitted on train rather than on dev because dev is what the candidate is
    ranked by: picking the threshold there would tune the reported number on the
    same rows it is reported for. Train scores are already available at fit time
    and cost nothing.
    """
    s = score_array(s, len(y))
    if not (y == 1).any() or not (y == 0).any():
        return 0.0
    cand = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
    return float(max(cand, key=lambda t: balanced_accuracy(y, s, float(t))))


def auc_by_scale(
    bundle: FeatureBundle, scores: np.ndarray, min_per_class: int = 30
) -> dict[str, float]:
    """AUROC within source-scale buckets.

    Buckets with too few of either class are skipped rather than reported with
    a number no one should trust.
    """
    short = np.minimum(bundle.width, bundle.height)
    out: dict[str, float] = {}
    for lo, hi in SCALE_BUCKETS:
        m = (short >= lo) & (short < hi)
        if m.sum() == 0:
            continue
        y = bundle.y[m]
        if min(int((y == 0).sum()), int((y == 1).sum())) < min_per_class:
            continue
        label = f"short_side_{lo}_{hi if hi < 10**6 else 'inf'}"
        out[label] = _auc(y, scores[m])
    return out


@dataclass
class Result:
    """One program's full scorecard."""

    program: str
    backbone: str
    variant_auc: dict[str, float] = field(default_factory=dict)
    variant_bacc: dict[str, float] = field(default_factory=dict)
    threshold: float = 0.0
    batch_shift: float = 0.0
    per_group: dict[str, float] = field(default_factory=dict)
    by_source_format: dict[str, float] = field(default_factory=dict)
    by_scale: dict[str, float] = field(default_factory=dict)
    cross_source: dict = field(default_factory=dict)
    views: list = field(default_factory=list)
    n_train: int = 0
    nulls: dict[str, float] = field(default_factory=dict)
    dataset_separability: dict[str, float] = field(default_factory=dict)
    fpr95: float = float("nan")
    cost: dict[str, float] = field(default_factory=dict)
    #: Which collections carry the objective. Empty means every scored
    #: collection does, which is the v2 behaviour. v3 names four unsaturated
    #: benchmarks plus the robustness pool: the five saturated collections
    #: stayed in `cross_source` and stopped steering the search, because they
    #: held 56% of the objective weight while holding 16% of its remaining
    #: headroom.
    feedback_collections: tuple = ()

    @property
    def bacc(self) -> float:
        """Balanced accuracy on native dev at the train-fitted threshold.

        Reported next to AUROC rather than instead of it because the two
        disagree in the case that matters: a program emitting within-batch ranks
        can hold AUROC at 0.99 while its accuracy at any fixed threshold is set
        by the evaluated set's class ratio. `batch_shift` says whether this
        number means anything — see `inner_loop.batch_invariance_shift`.
        """
        return self.variant_bacc.get("native", float("nan"))

    @property
    def joint(self) -> float:
        """The mean of AUROC and balanced accuracy on native dev.

        The search optimised AUROC alone for sixty-one iterations and produced a
        ranker rather than a classifier. Averaging the two makes the objective
        name both properties the benchmark table asks for.
        """
        a, b = self.auc, self.bacc
        return float(np.mean([a, b])) if np.isfinite(a) and np.isfinite(b) else a

    @property
    def auc(self) -> float:
        """Headline number: cross-generator AUROC on the native variant."""
        return self.variant_auc.get("native", float("nan"))

    @property
    def format_gap(self) -> float:
        """Spread across re-encode variants. Lower is better.

        **Only comparable between programs measured on the same variants.** A
        program whose views have not been extracted for every variant is scored
        on the subset that exists, and a spread over {native, q95} is naturally
        far smaller than one over {native, q95, q75, q50, webp} — the harsh
        re-encodes are the ones that move the number. Comparing the two reads as
        an 18x robustness win that is entirely an artefact of coverage.
        ``format_gap_variants`` records what was actually measured; use
        ``format_gap_over`` to compare on a common set.

        Also not comparable to the 1.1-point figure quoted for MIRROR: that is a
        spread across an image's *original* container under a single
        unification, this is a spread across re-encode strengths.
        """
        vals = [v for v in self.variant_auc.values() if np.isfinite(v)]
        return float(max(vals) - min(vals)) if len(vals) > 1 else float("nan")

    @property
    def format_gap_variants(self) -> list:
        """Which variants the format gap was computed over."""
        return sorted(k for k, v in self.variant_auc.items() if np.isfinite(v))

    def format_gap_over(self, variants: list) -> float:
        """Format gap restricted to a named variant set, for fair comparison."""
        vals = [
            self.variant_auc[v]
            for v in variants
            if v in self.variant_auc and np.isfinite(self.variant_auc[v])
        ]
        return float(max(vals) - min(vals)) if len(vals) > 1 else float("nan")

    @property
    def xdev_mean(self) -> float:
        """Mean AUROC across the cross-source dev sets.

        Reported beside ``auc`` rather than folded into it. The in-distribution
        dev holds three generator families; a search run long enough against
        three families will fit them, and the only cheap way to see that is a
        score on data the training pool never touched. A candidate that gains on
        ``auc`` while this falls is overfitting the dev split, not improving.
        """
        vals = [v["auc"] for v in self._benchmarks_only().values()
                if isinstance(v, dict) and np.isfinite(v.get("auc", float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    @property
    def xdev_joint(self) -> float:
        """Mean of joint(AUROC, balanced accuracy) across the cross-source sets.

        This is the quantity the published comparison table is built from, one
        benchmark at a time, so it is the one a search aimed at that table should
        be steered by. ``xdev_mean`` keeps reporting AUROC alone because the
        archive's history is in those units and the two should stay comparable.

        Averaging *joint per set* rather than joint of the averages is
        deliberate: a program can hold a high pooled AUROC while its balanced
        accuracy collapses on one benchmark whose class ratio differs from the
        rest, and averaging the per-set joints makes that benchmark cost
        something instead of being diluted.
        """
        vals = []
        for v in self._benchmarks_only().values():
            if not isinstance(v, dict):
                continue
            # A collection the program could only score on a handful of rows is
            # not a measurement of that collection. `scale_half` needs a short
            # side of 448 and most evaluation images are smaller, so a program
            # declaring it was left with 107 of 4,000 rows on one set and 1,019
            # on another -- and those AUROCs, whose standard error is around
            # 0.05, were being averaged as equals with sets of 4,000 whose
            # promotion margins are 0.007. Views intersect their validity masks,
            # so every extra view can only shrink this further.
            #
            # Dropped rather than down-weighted: a 3% sample is not a noisy
            # estimate of the set, it is a different and easier set, made of
            # whichever images happened to be large enough.
            if int(v.get("n", 0)) < XDEV_MIN_ROWS:
                continue
            a, b = v.get("auc", float("nan")), v.get("bacc", float("nan"))
            if np.isfinite(a) and np.isfinite(b):
                vals.append(0.5 * (a + b))
        return float(np.mean(vals)) if vals else float("nan")

    def _benchmarks_only(self) -> dict:
        """cross_source without the post-processing arms.

        The arms are eight degraded copies of one 1,640-image pool. Averaged in
        as equals they would move `xdev_joint` and `xdev_mean` by more than the
        benchmarks do, which makes both numbers incomparable to the v2.3 archive
        they are reported against and turns the promotion floor into a vote by
        one content pool. The objective is where the arms belong, grouped.
        """
        return {k: v for k, v in self.cross_source.items()
                if not k.startswith(ROBUSTNESS_PREFIX)}

    @property
    def xdev_coverage(self) -> float:
        """Fraction of the held-out collections that were scored on enough rows.

        Reported beside xdev_joint because the two answer different questions:
        the score says how well the program did on the sets it could read, this
        says how much of the held-out layer that was. A program that scores 0.94
        on three of eleven collections has not beaten one that scores 0.93 on
        all eleven.
        """
        bench = self._benchmarks_only()
        if not bench:
            return float("nan")
        ok = sum(1 for v in bench.values()
                 if isinstance(v, dict) and int(v.get("n", 0)) >= XDEV_MIN_ROWS)
        return round(ok / len(bench), 4)

    def _scored(self) -> dict[str, float]:
        """Per-collection joint, for the collections with enough valid rows."""
        out = {}
        for k, v in self.cross_source.items():
            if not isinstance(v, dict) or int(v.get("n", 0)) < XDEV_MIN_ROWS:
                continue
            a, b = v.get("auc", float("nan")), v.get("bacc", float("nan"))
            if np.isfinite(a) and np.isfinite(b):
                out[k] = 0.5 * (a + b)
        return out

    def _in_feedback(self, name: str) -> bool:
        return not self.feedback_collections or name in self.feedback_collections

    @property
    def generalization(self) -> dict[str, float]:
        """Feedback collections that are independent benchmarks, by name."""
        return {k: v for k, v in self._scored().items()
                if self._in_feedback(k) and not k.startswith(ROBUSTNESS_PREFIX)}

    @property
    def robustness(self) -> dict:
        """The post-processing pool, summarised.

        ``retention`` is the quantity the robustness claim is about: how much of
        the undegraded score survives the degraded arms. It is reported beside
        ``mean`` rather than instead of it because they fail differently — a
        program that is weak everywhere has high retention and a low mean, and a
        program that is strong until the first re-encode has the opposite.

        No arm is a gate. The objective takes the mean, so every arm applies
        continuous pressure and none of them can be satisfied by clearing a
        threshold and stopping. That is deliberate: the measured failure is a
        7-point balanced-accuracy collapse on two unseen generators under mild
        JPEG, and a pass/fail line at any single quality would be gamed by the
        arm next to it.
        """
        arms = {k: v for k, v in self._scored().items()
                if self._in_feedback(k) and k.startswith(ROBUSTNESS_PREFIX)}
        if not arms:
            return {}
        ref = arms.get(ROBUSTNESS_REFERENCE)
        degraded = {k: v for k, v in arms.items() if k != ROBUSTNESS_REFERENCE}
        mean = float(np.mean(list(arms.values())))
        out = {"arms": arms, "mean": mean, "n_arms": len(arms)}
        if ref is not None and degraded and ref > 0:
            worst = min(degraded, key=lambda k: degraded[k])
            out.update(reference=ref,
                       retention=float(np.mean(list(degraded.values())) / ref),
                       worst_arm=worst,
                       worst_retention=float(degraded[worst] / ref),
                       spread=float(max(degraded.values()) - min(degraded.values())))
        return out

    @property
    def objective(self) -> float:
        """What the search is steered by: generalisation, with robustness as one term.

        The robustness pool contributes a single term however many arms it has.
        Eight arms of one 1,640-image content pool entering as eight equals
        would put half the objective on 200 content IDs, and the cheapest way to
        move it would be to fit those reals.

        Falls back to ``xdev_joint`` when no feedback collections are configured,
        so a v2 spec keeps its own objective and the archives stay comparable.
        The fallback is unconditional rather than "when no terms were found": a
        v2 spec pointed at an xdev directory that happens to hold robustness arms
        would otherwise pick them up and silently optimise a different number.
        """
        if not self.feedback_collections:
            return self.xdev_joint
        gen, rob = self.generalization, self.robustness
        terms = list(gen.values())
        if rob:
            terms.append(rob["mean"])
        return float(np.mean(terms)) if terms else self.xdev_joint

    @property
    def surface(self) -> dict:
        """The objective, broken out per dimension, with identities removed.

        Until now the proposer saw one scalar. It could tell that a candidate
        was worse and not where, so a session had nothing to form a hypothesis
        about except the program text — which is most of why the research reads
        as parameter nudging. This gives it the shape of the loss.

        Names are positional and stable within a run (``g1..gN`` ordered by
        collection name, ``d0..dN`` by arm), and nothing here says what a
        dimension is. A search told which axis it is graded on can special-case
        that axis; the claim is about programs that survive axes they were not
        told about. ``operations.json`` in the suite archive holds the mapping
        for anyone reviewing the run.
        """
        gen = self.generalization
        g = {f"g{i}": round(v, 4) for i, (_, v) in
             enumerate(sorted(gen.items()), start=1)}
        out = {"objective": round(self.objective, 4), "generalization": g}
        if len(g) > 1:
            out["generalization_worst"] = min(g, key=lambda k: g[k])
        rob = self.robustness
        if rob:
            arms = sorted(rob["arms"])
            out["robustness"] = {
                "dims": {a.removeprefix(ROBUSTNESS_PREFIX): round(rob["arms"][a], 4)
                         for a in arms},
                "mean": round(rob["mean"], 4),
            }
            if "retention" in rob:
                out["robustness"].update(
                    reference_dim=ROBUSTNESS_REFERENCE.removeprefix(ROBUSTNESS_PREFIX),
                    retention=round(rob["retention"], 4),
                    worst_dim=rob["worst_arm"].removeprefix(ROBUSTNESS_PREFIX),
                    worst_retention=round(rob["worst_retention"], 4),
                    spread=round(rob["spread"], 4))
            out["robustness"]["note"] = (
                "Dimensions are fixed evaluation-side post-processing of one "
                "content pool. Their identities and operations are not disclosed. "
                "The reference dimension is undegraded; retention is the mean of "
                "the others over it.")
        return out

    @property
    def scale_gap(self) -> float:
        """Spread across source-scale buckets.

        This is the diagnostic that stands in for a size-matched control set,
        because no such set exists here: matching dev on exact (width, height)
        leaves 28 of 4,686 images, since only 5 of 1,725 size cells hold both
        labels. A program whose advantage is uniform across scale buckets is
        not simply reading scale; one that collapses in the overlap bucket is.
        """
        vals = [v for v in self.by_scale.values() if np.isfinite(v)]
        return float(max(vals) - min(vals)) if len(vals) > 1 else float("nan")

    @property
    def clears_nulls(self) -> bool:
        """True when the score beats every null the *model* could have exploited.

        The distinction matters and it is easy to get backwards. Image
        dimensions separate this dev set at AUROC 0.99, but a program only ever
        sees a 224x224 crop, so width and height are not information it has.
        Gating on that number would fail every program forever while saying
        nothing about any of them. It belongs in ``dataset_separability`` as a
        property of the benchmark.

        What a program *can* exploit is anything present in the pixels it
        receives — compression artefacts above all — so that is what gates.
        """
        worst = max(
            (
                v
                for k, v in self.nulls.items()
                if np.isfinite(v) and k.endswith("_auc")
            ),
            default=0.5,
        )
        return bool(np.isfinite(self.auc) and self.auc > worst + NULL_MARGIN)

    @classmethod
    def from_dict(cls, d: dict) -> "Result":
        """Rebuild from ``to_dict``, for a result that crossed a process.

        Only the keys ``to_dict`` writes are restored, and every one of them is
        already reduced to a rounded scalar or a plain dict -- so this is a
        faithful reconstruction of what the archive would have held, not of the
        in-memory object. Properties like `joint` and `xdev_joint` are recomputed
        from those scalars, which is why they must survive the round trip intact.
        """
        r = cls(program=d.get("program", ""), backbone=d.get("backbone", ""))
        r.views = list(d.get("views") or [])
        r.n_train = int(d.get("n_train", 0) or 0)
        r.variant_auc = dict(d.get("variant_auc") or {})
        r.per_group = dict(d.get("per_group") or {})
        r.by_scale = dict(d.get("by_scale") or {})
        r.cross_source = dict(d.get("cross_source") or {})
        r.feedback_collections = tuple(d.get("feedback_collections") or ())
        r.by_source_format = dict(d.get("by_source_format") or {})
        r.nulls = dict(d.get("nulls") or {})
        r.dataset_separability = dict(d.get("dataset_separability") or {})
        r.cost = dict(d.get("cost") or {})
        r.threshold = float(d.get("threshold") or 0.0)
        r.batch_shift = float(d.get("batch_shift") or 0.0)
        fpr = d.get("fpr_at_tpr95")
        r.fpr95 = float(fpr) if fpr is not None else float("nan")
        # `variant_bacc.native` carries `bacc`, and `joint` needs both halves.
        # Rebuilding it from the flattened pair rather than trusting a copy is
        # what keeps a cross-process row identical to an in-process one.
        bacc = d.get("bacc")
        if bacc is not None:
            r.variant_bacc = {"native": float(bacc)}
        return r

    def to_dict(self) -> dict:
        return {
            "program": self.program,
            "backbone": self.backbone,
            "views": self.views,
            "n_train": self.n_train,
            "auc": round(self.auc, 4),
            "format_gap": round(self.format_gap, 4),
            "format_gap_variants": self.format_gap_variants,
            "scale_gap": round(self.scale_gap, 4),
            "clears_nulls": self.clears_nulls,
            "variant_auc": {k: round(v, 4) for k, v in self.variant_auc.items()},
            "per_group": {k: round(v, 4) for k, v in self.per_group.items()},
            "by_scale": {k: round(v, 4) for k, v in self.by_scale.items()},
            "cross_source": self.cross_source,
            "bacc": round(self.bacc, 4) if np.isfinite(self.bacc) else None,
            "joint": round(self.joint, 4) if np.isfinite(self.joint) else None,
            "threshold": round(self.threshold, 4),
            "batch_shift": round(self.batch_shift, 6),
            "xdev_mean": (round(self.xdev_mean, 4)
                          if np.isfinite(self.xdev_mean) else None),
            "xdev_joint": (round(self.xdev_joint, 4)
                           if np.isfinite(self.xdev_joint) else None),
            # Travels with the score, because the two are only interpretable
            # together: 0.94 over three collections is not better than 0.93 over
            # eleven, and without this the archive cannot tell them apart.
            "xdev_coverage": (self.xdev_coverage
                              if np.isfinite(self.xdev_coverage) else None),
            # The v3 objective and its per-dimension breakdown. `objective`
            # falls back to `xdev_joint` when no feedback collections are
            # configured, so a v2 row round-trips unchanged.
            "feedback_collections": list(self.feedback_collections),
            "objective": (round(self.objective, 4)
                          if np.isfinite(self.objective) else None),
            "surface": self.surface,
            "by_source_format": {
                k: round(v, 4) for k, v in self.by_source_format.items()
            },
            "nulls": {k: round(v, 4) for k, v in self.nulls.items()},
            "dataset_separability": {
                k: round(v, 4) for k, v in self.dataset_separability.items()
            },
            "fpr_at_tpr95": round(self.fpr95, 4),
            "cost": self.cost,
        }


def evaluate(
    program: DetectorProgram,
    dev_variants: dict[str, FeatureBundle],
    train: FeatureBundle | None = None,
    unified_variant: str = "jpeg_q95",
    cross_source: dict | None = None,
    feedback_collections: tuple = (),
) -> Result:
    """Score a fitted program across every format variant of the dev set.

    ``dev_variants`` must be keyed by variant name and must contain "native".
    All bundles have to be row-aligned — they come from the same manifest, so
    the per-source-format stratification below is valid.

    ``train`` is what the size null is fitted on. Omitting it falls back to the
    oracle form, which no program can clear; pass the training bundle so the
    gate compares against an achievable shortcut rather than a memoriser.
    """
    if "native" not in dev_variants:
        raise ValueError("dev_variants must include 'native'")

    native = dev_variants["native"]
    res = Result(program=type(program).__name__, backbone=native.backbone,
                 feedback_collections=tuple(feedback_collections))

    for name, bundle in dev_variants.items():
        try:
            res.variant_auc[name] = _auc(bundle.y, score_array(program.score(bundle), len(bundle)))
        except KeyError as _ke:
            # This variant lacks a view the program needs. Recorded as absent
            # rather than as a score, so the format gap is computed over the
            # points that exist instead of over a fabricated one.
            #
            # Printed, because the same guard also swallowed every other
            # KeyError the scoring path could raise -- see the note on the
            # cross-source loop below.
            print(f"  [variant] {name}: KeyError {_ke} -- absent", flush=True)
            continue

    # The threshold comes from the training scores and is then frozen across
    # every variant and every cross-source set, so balanced accuracy is
    # comparable across them rather than re-tuned per table cell.
    if train is not None:
        res.threshold = fit_threshold(train.y, program.score(train))
    for name, bundle in dev_variants.items():
        try:
            res.variant_bacc[name] = balanced_accuracy(
                bundle.y, program.score(bundle), res.threshold
            )
        except KeyError as _ke:
            # Silent here is worse than it looks: xdev_joint requires BOTH auc
            # and bacc to be finite, so a variant that scored fine for AUROC and
            # failed only here drops out of the promotion metric entirely while
            # still appearing in variant_auc.
            print(f"  [bacc] {name}: KeyError {_ke} -- absent", flush=True)
            continue

    native_scores = score_array(program.score(native), len(native))
    res.per_group = per_group_auc(native, native_scores)
    res.fpr95 = fpr_at_tpr(native.y, native_scores)
    res.cost = program.get_cost()

    # Model-visible nulls: what the 224 crop actually carries. Format survives
    # here because compression artefacts live in the pixels.
    res.nulls = {"format_auc": _auc(native.y, (native.fmt != "JPEG").astype(int))}

    # Benchmark properties: separable by metadata the model never receives.
    # Reported so the dev set's weakness stays visible, never used as a gate.
    sep = shortcut_nulls_on(native, fit_on=train)
    res.dataset_separability = {
        "exact_size_auc_trainfit": sep["exact_size_auc"],
        "size_null_coverage": sep.get("size_null_coverage", float("nan")),
        "exact_size_auc_oracle": shortcut_nulls_on(native)["exact_size_auc"],
    }

    # Scale stratification: the stand-in for a size-matched control.
    res.by_scale = auc_by_scale(native, native_scores)

    for name, bundle in (cross_source or {}).items():
        try:
            s = score_array(program.score(bundle), len(bundle))
        except KeyError as _ke:
            # A silent `continue` here hid every xdev failure: n_cross was 11
            # but cross_source stayed empty and xdev_joint was nan. The guard
            # exists for programs that genuinely lack a view the bundle has,
            # but it must not also absorb unrelated KeyErrors. Print the error
            # so the failure is visible, then skip this set rather than abort.
            import traceback as _tb
            print(f"  [xdev] {name}: KeyError {_ke} -- skipped\n"
                  f"{''.join(_tb.format_exc()[-600:])}", flush=True)
            continue
        rec = {"n": int(len(bundle)), "auc": round(_auc(bundle.y, s), 4),
               "bacc": round(balanced_accuracy(bundle.y, s, res.threshold), 4)}
        fmt_known = np.asarray(bundle.fmt) != "NA"
        rec["format_null_coverage"] = round(float(fmt_known.mean()), 4)
        rec["format_auc"] = (float(_auc(bundle.y, (bundle.fmt != "JPEG").astype(int)))
                             if fmt_known.all() else None)
        per = per_group_auc(bundle, s)
        if per:
            rec["worst_generator"] = min(per.items(), key=lambda kv: kv[1])
            rec["n_generators"] = len(per)
        res.cross_source[name] = rec

    # The DDA-style check: after everything is re-encoded to one container, does
    # the score still depend on what the container *used to be*? A spread here
    # means the program is reading compression history, not generation.
    if unified_variant in dev_variants:
        uni = dev_variants[unified_variant]
        try:
            uni_scores = score_array(program.score(uni), len(uni))
        except KeyError as _ke:
            # Early return abandons by_source_format and everything after it,
            # so the result travels with checks silently missing rather than
            # recorded as not-run.
            print(f"  [unified] {unified_variant}: KeyError {_ke} -- "
                  f"source-format breakdown skipped", flush=True)
            return res
        for src in sorted(set(uni.fmt)):
            m = uni.fmt == src
            if m.sum() >= 100 and len(np.unique(uni.y[m])) > 1:
                res.by_source_format[f"{unified_variant}|src={src}"] = _auc(
                    uni.y[m], uni_scores[m]
                )

    return res
