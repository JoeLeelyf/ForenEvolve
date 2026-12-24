"""The admission gate: arithmetic over held-out outcomes, no model in the loop.

Adapted from ``Recuris/src/recuris/metaagent/gates.py``, whose docstring states
the design argument better than a paraphrase would:

    A model proposes; whether the proposal is kept is decided by arithmetic
    over held-out outcomes. That asymmetry is the load-bearing part of the
    whole system.

One thing had to change in the port. Recuris compares per-item scores, so it
bootstraps over items directly. Our metric is AUROC over a whole split, which
is not a mean of per-item numbers — so the resampling happens over *groups*
(generator families for fakes, source leaves for reals) and both AUROCs are
recomputed on each resample. That keeps the comparison paired, and it respects
the fact that images from one generator are not independent draws. Resampling
images instead would report an interval far narrower than the evidence
supports, which is the same failure Recuris warns about at the trial level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass
class Verdict:
    accept: bool
    net: float
    ci: tuple[float, float]
    n_improved: int
    n_regressed: int
    reason: str

    def to_dict(self) -> dict:
        return {
            "accept": self.accept,
            "net": round(self.net, 4),
            "ci": [round(self.ci[0], 4), round(self.ci[1], 4)],
            "n_improved": self.n_improved,
            "n_regressed": self.n_regressed,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Verdict":
        """Rebuild from ``to_dict``, for a verdict that crossed a process.

        The round trip carries the rounded numbers, not the originals. That is
        deliberate: a verdict is a decision plus the evidence printed beside it,
        and nothing downstream re-reads `net` at full precision.
        """
        ci = d.get("ci") or [float("nan"), float("nan")]
        return cls(
            accept=bool(d["accept"]),
            net=float(d.get("net", float("nan"))),
            ci=(float(ci[0]), float(ci[1])),
            n_improved=int(d.get("n_improved", 0)),
            n_regressed=int(d.get("n_regressed", 0)),
            reason=str(d.get("reason", "")),
        )


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def collection_paired_gate(base: dict, candidate: dict, seed: int = 0) -> Verdict:
    """Paired joint-score bootstrap over collections, never individual images.

    The caller must verify identical row identities before computing metrics.
    This tests improvement over a frozen reference on the selection surface;
    it does not make adaptive L3 selection an independent generalization test.
    """
    if set(base) != set(candidate) or len(base) < 2:
        raise ValueError("paired comparison requires identical collections")
    deltas = []
    for key in sorted(base):
        a, b = base[key], candidate[key]
        if a["n"] != b["n"]:
            raise ValueError("paired comparison requires identical support")
        if a["n"] < 1000:
            continue
        deltas.append(0.5 * (b["auc"] + b["bacc"] - a["auc"] - a["bacc"]))
    d = np.asarray(deltas)
    if len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("insufficient finite paired collections")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(4000, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    accept = bool(lo > 0)
    return Verdict(accept, float(d.mean()), (float(lo), float(hi)),
                   int((d > 0).sum()), int((d < 0).sum()),
                   "collection-paired joint CI excludes zero" if accept else
                   "collection-paired joint improvement is not significant")


def held_out_paired_gate(
    y: np.ndarray,
    groups: np.ndarray,
    base_scores: np.ndarray,
    cand_scores: np.ndarray,
    alpha: float = 0.05,
    reg_cap: int = 0,
    n_boot: int = 2000,
    seed: int = 0,
    material: float = 0.005,
) -> Verdict:
    """Cluster-bootstrap paired test on the AUROC difference.

    ACCEPT iff the confidence interval on (candidate - base) excludes zero on
    the improving side *and* at most ``reg_cap`` per-generator AUROCs regressed
    by more than ``material``.

    ``material`` defaults to 0.005 rather than 0 because AUROC on a few thousand
    images wobbles at the third decimal. With ``reg_cap`` as a hard rejection
    condition, counting that wobble as a regression would turn the gate into a
    coin flip — the same reason Recuris introduced the parameter.
    """
    uniq = np.unique(groups)
    fake_groups = [g for g in uniq if ((groups == g) & (y == 1)).any()]

    # Per-generator regressions, measured against the shared real pool so the
    # comparison for each generator is paired on identical negatives.
    real = y == 0
    n_up = n_dn = 0
    for g in fake_groups:
        m = (groups == g) | real
        if len(np.unique(y[m])) < 2:
            continue
        d = _auc(y[m], cand_scores[m]) - _auc(y[m], base_scores[m])
        if not np.isfinite(d):
            continue
        if d > material:
            n_up += 1
        elif d < -material:
            n_dn += 1

    rng = np.random.default_rng(seed)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = np.empty(n_boot)
    n_valid = 0
    for b in range(n_boot):
        picked = rng.choice(len(uniq), size=len(uniq), replace=True)
        take = np.concatenate([idx_by_group[uniq[i]] for i in picked])
        yb = y[take]
        if len(np.unique(yb)) < 2:
            continue
        diffs[n_valid] = _auc(yb, cand_scores[take]) - _auc(yb, base_scores[take])
        n_valid += 1

    if n_valid < n_boot // 10:
        return Verdict(False, 0.0, (0.0, 0.0), n_up, n_dn,
                       "too few resamples contained both labels")

    diffs = np.sort(diffs[:n_valid])
    lo = float(diffs[int((alpha / 2) * n_valid)])
    hi = float(diffs[min(n_valid - 1, int((1 - alpha / 2) * n_valid))])
    net = float(_auc(y, cand_scores) - _auc(y, base_scores))

    accept = bool(lo > 0 and n_dn <= reg_cap)
    if accept:
        reason = "net improvement, CI excludes 0"
    elif lo > 0:
        reason = f"{n_dn} regressed generators exceeds the cap of {reg_cap}"
    elif hi < 0:
        # Distinguishing this from a straddling interval matters: the proposer
        # reads these strings, and "not significant" would tell it the mechanism
        # is untested when in fact it was tested and clearly lost.
        reason = "significantly worse, CI entirely below 0"
    else:
        reason = "CI includes 0: not significant"
    return Verdict(accept, net, (lo, hi), n_up, n_dn, reason)


def leakage_check(source: str, forbidden: tuple[str, ...]) -> tuple[bool, str]:
    """Reject a candidate whose source names a dataset, generator or split.

    Meta-Harness enforces the same rule on its proposer ("Never mention dataset
    names in system code, prompts, or comments") because a program that special
    -cases a named generator is fitting the benchmark, not detecting anything.
    Here it is checked in code rather than trusted to the prompt.
    """
    low = source.lower()
    hits = [t for t in forbidden if t.lower() in low]
    if hits:
        return False, f"names forbidden identifiers: {sorted(set(hits))}"
    return True, "clean"
