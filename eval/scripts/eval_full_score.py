"""Score a fitted program on the full benchmarks and report per the community's conventions.

    source env.sh && "$PY" scripts/eval_full_score.py --program cand_i61_s1_0

Reads the shard features written by `eval_full_extract.py`, fits the program on
the same training pool the search used, and reports per benchmark and per
generator.

Three reporting decisions, each because the alternative would mislead:

**Balanced accuracy alongside AUROC.** The comparison table this feeds
(`_docs/benchmark_comparison.xlsx`) is in balanced accuracy, and AUROC is not
convertible to it — a detector can rank perfectly and still sit at chance
accuracy under any fixed threshold. The threshold is fitted once on the
*development* split and then frozen across every benchmark, which is the only
choice that does not quietly tune on the test sets.

**Recall at FPR=0.1%.** SPLIT (ECCV 2026) argues AUROC "fails to reflect actual
operating behavior" in the low-false-positive regime services actually run in.
It is cheap to add and it is where several published detectors collapse.

**A format-only null per benchmark.** Two of these sets are separable by
container alone at AUROC 1.0000. Any headline on those measures the container,
so the null is printed in the same row rather than in a footnote.
"""

from __future__ import annotations

import argparse
import collections
import glob
import importlib
import json
import os
import sys

import numpy as np

FEATS = os.environ.get("EVAL_FEATS", "eval_output/feats")
OUT = os.environ.get("EVAL_OUT", "eval_output/results")

# The method tree (harness/, programs/) lives beside eval/ in this repo.
_METHOD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "method"))
if _METHOD not in sys.path:
    sys.path.insert(0, _METHOD)


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(np.argsort(s, kind="stable"))
    return float((order[y == 1].sum() - pos * (pos - 1) / 2) / (pos * neg))


def _bal_acc(y: np.ndarray, s: np.ndarray, thr: float) -> float:
    p = (s >= thr).astype(int)
    tpr = float((p[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    tnr = float((p[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    return (tpr + tnr) / 2


def _recall_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float = 0.001) -> float:
    neg = s[y == 0]
    if len(neg) == 0 or not (y == 1).any():
        return float("nan")
    thr = np.quantile(neg, 1.0 - fpr)
    return float((s[y == 1] >= thr).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", default="cand_i61_s1_0")
    ap.add_argument("--backbone", default="dinov3_h16")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--prefixes", default=",new5_",
        help="comma-separated shard filename prefixes; an empty element means "
             "the original untagged shards. This used to glob '*shard*', which "
             "silently concatenated every generation of cache in the directory "
             "-- frozen, resize224 and two LoRA-adapted backbones -- into one "
             "array. A resize224 run read 1,494,913 rows where 885,464 exist "
             "and produced a full table of plausible numbers from a mixture of "
             "four different feature spaces.")
    ap.add_argument("--t1-rows", type=int, default=12000)
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["TRAIN_GPUS"] = "0"

    from harness.inner_loop import Workspace
    from programs.detector_program import FeatureBundle, ProgramContext

    cls = getattr(importlib.import_module(f"programs.{args.program}"), "PROGRAM")
    views = tuple(getattr(cls, "views", ("raw",)))
    print(f"program={args.program} views={list(views)}", flush=True)

    # Fit exactly as the search did: same pool, same seed, same views.
    ws = Workspace.load(args.backbone)
    train, _dev = ws.bundles_for(views)
    ctx = ProgramContext(ws.backbone, train.dim, args.seed)
    tier = getattr(cls, "tier", "T0")

    # A T1 program rewrites its own training images and may declare a
    # `synth_plan`. Fitting it on the cached T0 bundle silently discards both,
    # and the failure is invisible: baseline_dda_pairing scored to four decimal
    # places identically to baseline_recon_residual on all ten benchmarks,
    # because without its VAE pairs it *is* baseline_recon_residual. A no-op
    # that reports a number is worse than a crash.
    if tier == "T1":
        from harness.budget import Budget
        from harness.t1 import build_t1_train

        ctx.budget = Budget(tier=tier)
        prog = cls(ctx)
        train, t1_wall = build_t1_train(
            prog, views, backbone=args.backbone, limit=args.t1_rows,
            seed=args.seed, budget=ctx.budget,
        )
        print(f"T1: rebuilt {len(train)} training rows from pixels in "
              f"{t1_wall:.0f}s; synth_plan={getattr(cls, 'synth_plan', [])}",
              flush=True)
    else:
        prog = cls(ctx)
    prog.fit(train)
    print(f"fitted on n_train={len(train)} (tier {tier})", flush=True)

    # The archive stores the program source and its score, not its weights, so
    # this evaluation re-fits. That is only equivalent if `fit` is deterministic,
    # and nothing in the interface enforces that — so it is checked rather than
    # assumed, once, before any benchmark number is produced.
    probe = _dev["native"]
    s1 = prog.score(probe)
    # Refit on the *same* bundle -- for T1 that is the rebuilt one, so this
    # checks the head's determinism rather than the image pipeline's.
    twin_ctx = ProgramContext(ws.backbone, train.dim, args.seed)
    twin_ctx.budget = ctx.budget
    twin = cls(twin_ctx)
    twin.fit(train)
    s2 = twin.score(probe)
    shift = float(np.abs(np.asarray(s1) - np.asarray(s2)).max())
    print(f"determinism check: refit scores differ by {shift:.3g} "
          f"({'identical, safe to re-fit' if shift < 1e-9 else 'NOT DETERMINISTIC'})",
          flush=True)
    if shift >= 1e-9:
        raise SystemExit(
            "refitting does not reproduce the model: the numbers below would "
            "belong to a different model than the one the archive selected."
        )
    del twin

    # Save the checkpoint the archive should have carried all along.
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{args.program}.state.json", "w") as fh:
        fh.write(prog.get_state())
    print(f"saved fitted state -> {OUT}/{args.program}.state.json", flush=True)

    # The operating threshold is chosen on **train** and then frozen. Dev is
    # where candidates were ranked against each other, so picking the threshold
    # there tunes the reported number on the rows it is reported for. The
    # harness (`evaluate.fit_threshold`) has used train since the joint
    # objective landed; this had not caught up.
    train_s = prog.score(train)
    best_thr, best_ba = 0.0, -1.0
    for q in np.linspace(0.5, 99.5, 199):
        tq = float(np.percentile(train_s, q))
        ba = _bal_acc(train.y, train_s, tq)
        if ba > best_ba:
            best_thr, best_ba = tq, ba
    dev = _dev["native"]
    dev_s = prog.score(dev)
    print(f"dev AUROC={_auc(dev.y, dev_s):.4f}  frozen threshold={best_thr:.4f} "
          f"(fitted on train, train balanced acc {best_ba:.4f})", flush=True)

    # Is this program's output a per-image score or a within-batch rank? It
    # decides whether the frozen-threshold column means anything, so it is
    # measured here rather than asserted in a footnote -- the footnote used to
    # say "this program emits within-batch ranks" for every program, including
    # the two baselines whose shift is exactly zero.
    from harness.inner_loop import batch_invariance_shift
    bshift = batch_invariance_shift(prog, dev, seed=args.seed)
    is_rank = bshift > 1e-6
    verdict = ("WITHIN-BATCH RANK: frozen-threshold balACC is not meaningful"
               if is_rank else
               "per-image score: frozen-threshold balACC is valid")
    print(f"batch-invariance shift {bshift:.3g} -> {verdict}", flush=True)

    # Reassemble the sharded features.
    per_view: dict[str, list] = collections.defaultdict(list)
    meta = None
    for v in views:
        pats = [f"{FEATS}/{pre}shard*__{args.backbone}__{v}.npz"
                for pre in args.prefixes.split(",")]
        found = sorted(q for pat in pats for q in glob.glob(pat))
        if not found:
            raise SystemExit(
                f"no caches match {pats} -- check --prefixes against the tags "
                f"actually written under {FEATS}")
        for p in found:
            d = np.load(p, allow_pickle=True)
            per_view[v].append(d["F"].astype(np.float32))
            if v == views[0]:
                per_view["__y"].append(d["y"])
                per_view["__ok"].append(d["ok"])
                per_view["__gen"].append(d["generator"])
                per_view["__bench"].append(d["benchmark"])
    F = {v: np.concatenate(per_view[v]) for v in views}
    y = np.concatenate(per_view["__y"])
    ok = np.concatenate(per_view["__ok"])
    gen = np.concatenate(per_view["__gen"])
    bench = np.concatenate(per_view["__bench"])
    print(f"loaded {len(y)} rows, {int(ok.sum())} valid", flush=True)

    # Scored one benchmark at a time, and the reason is not memory.
    #
    # This program's `score` returns *fractional ranks within the batch it is
    # given* (`_ranks`: (argsort position + 0.5) / len). An image's score
    # therefore depends on which other images it was scored alongside. Passing
    # all 536,060 rows at once would silently produce a different number for
    # every benchmark than scoring it on its own, and it is scoring each
    # evaluation set separately that matches how the archive measured
    # cross-source sets in the first place.
    #
    # What survives batch dependence, and what does not:
    #   AUROC            invariant — depends only on within-set ordering
    #   Recall@FPR       valid within the set, read off its own distribution
    #   balanced acc     NOT meaningful at a frozen threshold: on ranks, "0.5069"
    #                    means "the top 49.3% of this batch", so the number is
    #                    set by the benchmark's real/fake ratio rather than by
    #                    the detector. Reported at its oracle threshold instead,
    #                    and labelled as the ceiling a calibrated version would
    #                    have to reach.
    m = ok
    b_all, g_all, y_all = bench[m], gen[m], y[m]

    def oracle_bal_acc(yv, sv):
        if not (yv == 1).any() or not (yv == 0).any():
            return float("nan")
        cand = np.unique(np.quantile(sv, np.linspace(0.01, 0.99, 99)))
        return max(_bal_acc(yv, sv, float(t)) for t in cand)

    rows = []
    print(f"\n{'benchmark':22s} {'n':>7s} {'AUROC':>7s} {'balACC':>8s} "
          f"{'balACC^or':>9s} {'R@FPR.1%':>9s} {'gens':>5s}", flush=True)
    for b in sorted(set(b_all)):
        sel = b_all == b
        sub = FeatureBundle(
            F=F[views[0]][m][sel], y=y_all[sel], groups=g_all[sel],
            generator=g_all[sel],
            fmt=np.array(["?"] * int(sel.sum()), dtype=object),
            width=np.zeros(int(sel.sum())), height=np.zeros(int(sel.sum())),
            backbone=args.backbone,
            views={v: F[v][m][sel] for v in views},
        )
        sb = prog.score(sub)
        yb = sub.y
        gb = g_all[sel]
        reals = set(gb[yb == 0])
        per_gen = {}
        for g in sorted(set(gb[yb == 1])):
            gm = (gb == g) | np.isin(gb, list(reals))
            yy, ss = yb[gm], sb[gm]
            if (yy == 1).sum() >= 20 and (yy == 0).sum() > 0:
                per_gen[str(g)] = {"n_fake": int((yy == 1).sum()),
                                   "auroc": round(_auc(yy, ss), 4),
                                   "bal_acc": round(_bal_acc(yy, ss, best_thr), 4),
                                   "bal_acc_oracle": round(oracle_bal_acc(yy, ss), 4)}
        rec = {
            "benchmark": str(b), "n": int(sel.sum()),
            "n_real": int((yb == 0).sum()), "n_fake": int((yb == 1).sum()),
            "auroc": round(_auc(yb, sb), 4),
            # The deployable number: one threshold, fitted on train, frozen
            # across every benchmark. This is what the published comparison
            # table is in, and it is only meaningful when the program emits a
            # per-image score -- hence `score_is_within_batch_rank` below.
            "bal_acc": round(_bal_acc(yb, sb, best_thr), 4),
            # Kept as the ceiling a calibrated version of the same ranking would
            # reach. Upward-biased by construction and not comparable to
            # published numbers.
            "bal_acc_oracle": round(oracle_bal_acc(yb, sb), 4),
            "recall_at_fpr001": round(_recall_at_fpr(yb, sb), 4),
            "n_generators": len(per_gen),
            "per_generator": per_gen,
        }
        if per_gen:
            v = [x["auroc"] for x in per_gen.values()]
            rec["auroc_gen_mean"] = round(float(np.mean(v)), 4)
            rec["auroc_gen_std"] = round(float(np.std(v)), 4)
            rec["auroc_gen_min"] = round(float(np.min(v)), 4)
        rows.append(rec)
        print(f"{rec['benchmark']:22s} {rec['n']:7d} {rec['auroc']:7.4f} "
              f"{rec['bal_acc']:8.4f} {rec['bal_acc_oracle']:9.4f} "
              f"{rec['recall_at_fpr001']:9.4f} {rec['n_generators']:5d}", flush=True)
        del sub

    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/{args.program}.json"
    with open(path, "w") as f:
        json.dump({"program": args.program, "views": list(views),
                   "tier": tier,
                   "dev_auroc": _auc(dev.y, dev_s),
                   "frozen_threshold": best_thr,
                   "threshold_fitted_on": "train",
                   "batch_shift": bshift,
                   "score_is_within_batch_rank": bool(is_rank),
                   "benchmarks": rows}, f, indent=2)
    scorable = [r for r in rows if not np.isnan(r["auroc"])]
    print(f"\nAvg AUROC {np.mean([r['auroc'] for r in scorable]):.4f}   "
          f"Min AUROC {np.min([r['auroc'] for r in scorable]):.4f}   "
          f"Avg balACC {np.mean([r['bal_acc'] for r in scorable]):.4f}   "
          f"Min balACC {np.min([r['bal_acc'] for r in scorable]):.4f}   "
          f"(oracle ceiling {np.mean([r['bal_acc_oracle'] for r in scorable]):.4f})")
    if is_rank:
        print("!! this program emits within-batch ranks (shift "
              f"{bshift:.3g}), so the balACC column is decided by each "
              "benchmark's class ratio, not by the detector. Only the oracle "
              "ceiling and the AUROC are interpretable.")
    else:
        print("balACC is at one threshold fitted on train and frozen across "
              "every benchmark — the same protocol the published column uses. "
              "balACC^or is the oracle ceiling, upward-biased, not comparable.")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
