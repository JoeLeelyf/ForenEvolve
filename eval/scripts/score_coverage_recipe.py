#!/usr/bin/env python3
"""Score the promoted detector on the whole suite, across mixed treatments.

    score_coverage.py --gpu 7 --arm F --parts fs3028:native,fb448:upscaled
    score_coverage.py --gpu 7 --arm T --parts fs3028:native,tb224:native \
                      --views raw,resize224

`score_fullset.py` reads one tag and assumes every row was prepared the same
way. Closing the coverage gap breaks both assumptions: the rows at 448 and above
keep the features already extracted for them, and only the rows below are
resampled. So the parts are named explicitly, each with the treatment it
carries, and every reported number is also broken out by treatment. A mean over
a mixed population with no such column invites the reading that the whole set
was upscaled.

Two properties are checked rather than trusted:

  * the head is refitted through this candidate's own adapter and must return
    the archived dev AUROC, dev bACC and threshold. The refit is deterministic
    by construction, so a mismatch means the adapter, the crop policy or the
    view order is not what the run scored;
  * the parts must not overlap. They are built from disjoint size bands, so a
    path in two of them would mean a row scored twice.

    Duplicates *within* one part are a different thing and are kept. The suite
    holds 5,000 image files twice: EvalGEN borrows its real images from
    DDA-COCO, and says so -- its generator field reads
    `real:coco_val2017[borrowed]` against DDA-COCO's `real:coco_val2017`. Both
    copies carry label 0 and the same size, so both land in the same band. A
    per-benchmark number is unaffected, because no benchmark repeats a file
    inside itself. What it does affect is any sentence of the form "evaluated on
    N images": 727,314 is the row count and 725,179 is the number of distinct
    files, and the >=448 population that earlier full-set runs reported on holds
    2,135 of the doubled rows. `unique_paths` is reported next to the row count
    so the two are never conflated again.

`train_image_op` is applied when extracting train, and not when extracting dev
or the benchmarks. That asymmetry is the tier contract, and getting it wrong is
invisible: dev never sees the op, so dev AUROC matches to four decimals while
the train-fitted threshold silently moves.
"""
from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

# Recipes copy (2026-09-26). Differences from fullset-eval-20260919/score_coverage.py:
#   * CODE is the recipe's own workspace, so a recipe's train re-extraction runs
#     through the harness it was scored with (Effort's export, DDA's vae_aligned);
#   * a program with a synth_plan gets its synthesised rows appended exactly as
#     harness/t2.adapt_backbone appends them, and the identity image op is kept
#     so they are synthesised -- the head the harness scored was fitted on them;
#   * FullFineTuned is optional (only the clipcnn tree has it);
#   * recipe feature tags are registered at 8 shards.
CODE = os.environ.get("RSI_CODE", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "method")))
sys.path.insert(0, CODE)
# Both overridable so an already-scored checkpoint can be re-read from the GFS
# feature archive and written somewhere that build_curves_and_traces does not glob.
FEATS = os.environ.get("RSI_EVAL_FEATS", "eval_output/feats")
OUT = os.environ.get("RSI_SCORE_OUT", "eval_output/coverage")
# Manifests stay where the queues built them, whatever OUT is redirected to.
MANIFESTS = os.environ.get("RSI_MANIFESTS", "eval_output/manifests")


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float("nan") if len(np.unique(y)) < 2 else float(roc_auc_score(y, s))


def _bal(y, s, t):
    p = s >= t
    if not (y == 1).any() or not (y == 0).any():
        return float("nan")
    return float((p[y == 1].mean() + (~p[y == 0]).mean()) / 2)


def _acc(y, s, t):
    return float(((s >= t) == (y == 1)).mean())


def load_program(path, name):
    spec = importlib.util.spec_from_file_location(f"cov_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.PROGRAM


#: Which manifest each tag was extracted from, and how it was sharded. The
#: shards written by `eval_full_extract.py` carry no image path, so the
#: disjointness check would silently degrade to "whatever parts happen to
#: record one". Reconstructed here instead: the extractor slices the manifest
#: contiguously, `rows[n*shard//k : n*(shard+1)//k]`, so the paths follow from
#: the manifest and the shard count with no ambiguity.
#: The shard count is the number of cards the extraction ran on, and the two
#: coverage arms ran on two while `fs3028` ran on three. Registering the wrong
#: number does not mis-map rows silently -- `_paths_for` refuses -- but it does
#: refuse at scoring time, after the extraction it was supposed to protect has
#: already finished.
PART_MANIFESTS = {
    "fs3028": ("fullset_scorable.parquet", 3),
    "fb448": ("below448.parquet", 2),
    "tb224": ("band224_447.parquet", 2),
    "fs35": ("fullset_scorable.parquet", 2),
    "fb35": ("below448.parquet", 4),
    "drct_n": ("drct2m_ge448.parquet", 4),
    "drct_u": ("drct2m_lt448.parquet", 4),
    "rc_n": ("realchain_ge448.parquet", 4),
    "rc_u": ("realchain_lt448.parquet", 4),
    "db_n": ("dailybenchfake_ge448.parquet", 4),
    "bll16_n": ("abl_ge448.parquet", 4),
    "bll16_u": ("abl_lt448.parquet", 4),
    "blv2l14_n": ("abl_ge448.parquet", 4),
    "blv2l14_u": ("abl_lt448.parquet", 4),
    "blclip_n": ("abl_ge448.parquet", 4),
    "blclip_u": ("abl_lt448.parquet", 4),
    "blrn50_n": ("abl_ge448.parquet", 4),
    "blrn50_u": ("abl_lt448.parquet", 4),
    "t0_n": ("abl_ge448.parquet", 4),
    "t0_u": ("abl_lt448.parquet", 4),
    "t0t1_n": ("abl_ge448.parquet", 4),
    "t0t1_u": ("abl_lt448.parquet", 4),
    "t2o_n": ("abl_ge448.parquet", 4),
    "t2o_u": ("abl_lt448.parquet", 4),
    "t0L1_n": ("abl_l1_ge448.parquet", 4),
    "t0L1_u": ("abl_l1_lt448.parquet", 4),
    "t0t1L1_n": ("abl_l1_ge448.parquet", 4),
    "t0t1L1_u": ("abl_l1_lt448.parquet", 4),
    "t2oL1_n": ("abl_l1_ge448.parquet", 4),
    "t2oL1_u": ("abl_l1_lt448.parquet", 4),
    "l16L1_n": ("abl_l1_ge448.parquet", 4),
    "l16L1_u": ("abl_l1_lt448.parquet", 4),
    "v2l14L1_n": ("abl_l1_ge448.parquet", 4),
    "v2l14L1_u": ("abl_l1_lt448.parquet", 4),
    "blh16L1_n": ("abl_l1_ge448.parquet", 4),
    "blh16L1_u": ("abl_l1_lt448.parquet", 4),
    "bll16L1_n": ("abl_l1_ge448.parquet", 4),
    "bll16L1_u": ("abl_l1_lt448.parquet", 4),
    "blv2l14L1_n": ("abl_l1_ge448.parquet", 4),
    "blv2l14L1_u": ("abl_l1_lt448.parquet", 4),
    "blclipL1_n": ("abl_l1_ge448.parquet", 4),
    "blclipL1_u": ("abl_l1_lt448.parquet", 4),
    "blrn50L1_n": ("abl_l1_ge448.parquet", 4),
    "blrn50L1_u": ("abl_l1_lt448.parquet", 4),
    "l16_n": ("abl_ge448.parquet", 2),
    "l16_u": ("abl_lt448.parquet", 2),
    "v2l14_n": ("abl_ge448.parquet", 2),
    "v2l14_u": ("abl_lt448.parquet", 2),
    "clip_n": ("abl_ge448.parquet", 4),
    "clip_u": ("abl_lt448.parquet", 4),
    "clipL1_n": ("abl_l1_ge448.parquet", 4),
    "clipL1_u": ("abl_l1_lt448.parquet", 4),
    "rn50_n": ("abl_ge448.parquet", 4),
    "rn50_u": ("abl_lt448.parquet", 4),
    "rn50L1_n": ("abl_l1_ge448.parquet", 4),
    "rn50L1_u": ("abl_l1_lt448.parquet", 4),
    "bce_n": ("abl_ge448.parquet", 4),
    "bce_u": ("abl_lt448.parquet", 4),
    "bceL1_n": ("abl_l1_ge448.parquet", 4),
    "bceL1_u": ("abl_l1_lt448.parquet", 4),
    "ms1_n": ("abl_ge448.parquet", 8),
    "ms1_u": ("abl_lt448.parquet", 8),
    "ms1L1_n": ("abl_l1_ge448.parquet", 8),
    "ms1L1_u": ("abl_l1_lt448.parquet", 8),
    "ms2_n": ("abl_ge448.parquet", 8),
    "ms2_u": ("abl_lt448.parquet", 8),
    "ms2L1_n": ("abl_l1_ge448.parquet", 8),
    "ms2L1_u": ("abl_l1_lt448.parquet", 8),
    "ms1p_n": ("abl_ge448.parquet", 8),
    "ms1p_u": ("abl_lt448.parquet", 8),
    "ms1pL1_n": ("abl_l1_ge448.parquet", 8),
    "ms1pL1_u": ("abl_l1_lt448.parquet", 8),
    "ms2p_n": ("abl_ge448.parquet", 8),
    "ms2p_u": ("abl_lt448.parquet", 8),
    "ms2pL1_n": ("abl_l1_ge448.parquet", 8),
    "ms2pL1_u": ("abl_l1_lt448.parquet", 8),
    "cf_n": ("cf_ge448.parquet", 2),
    "cf_u": ("cf_lt448.parquet", 2),
    "bu3028": ("band_u.parquet", 1),
    **{f"{r}{part}": (man, 8) for r in ("safe", "effort", "effort2", "dda")
       for part, man in (("_n", "abl_ge448.parquet"), ("_u", "abl_lt448.parquet"),
                         ("L1_n", "abl_l1_ge448.parquet"), ("L1_u", "abl_l1_lt448.parquet"))},
    "br3028": ("band_r.parquet", 1),
}


def _paths_for(tag, n_shards):
    """The image paths a tag's shards cover, in extraction order."""
    entry = PART_MANIFESTS.get(tag)
    if entry is None:
        return None
    name, declared = entry
    if declared != n_shards:
        raise SystemExit(
            f"tag {tag!r} was registered as {declared} shards but {n_shards} are "
            f"on disk; the row-to-path mapping would be wrong")
    rows = pd.read_parquet(f"{MANIFESTS}/{name}", columns=["path"])
    out = []
    n = len(rows)
    for s in range(n_shards):
        out.append(rows["path"].to_numpy(dtype=object)[n * s // n_shards:n * (s + 1) // n_shards])
    return np.concatenate(out)


def read_parts(parts, views, backbone):
    """Concatenate the named tags, carrying a treatment label per row."""
    acc = collections.defaultdict(list)
    for tag, treatment in parts:
        files = {v: sorted(glob.glob(f"{FEATS}/{tag}_shard*__{backbone}__{v}.npz"))
                 for v in views}
        counts = {v: len(f) for v, f in files.items()}
        if not all(counts.values()):
            raise SystemExit(f"tag {tag!r} is missing shards: {counts}")
        if len(set(counts.values())) != 1:
            raise SystemExit(f"tag {tag!r} has uneven shard counts: {counts}")
        for v in views:
            for p in files[v]:
                z = np.load(p, allow_pickle=True)
                acc[f"F:{v}"].append(z["F"])
                acc[f"ok:{v}"].append(z["ok"].astype(bool))
                if v == views[0]:
                    acc["y"].append(z["y"])
                    acc["gen"].append(z["generator"])
                    acc["bench"].append(z["benchmark"])
                    acc["treat"].append(np.full(len(z["y"]), treatment, dtype=object))
        recovered = _paths_for(tag, counts[views[0]])
        n_rows = sum(len(np.load(p, allow_pickle=True)["y"])
                     for p in files[views[0]])
        if recovered is not None and len(recovered) != n_rows:
            raise SystemExit(
                f"tag {tag!r}: manifest has {len(recovered)} rows but the shards "
                f"hold {n_rows}; the parts cannot be checked for overlap")
        acc["path"].append(recovered if recovered is not None
                           else np.full(n_rows, "", dtype=object))
        print(f"  part {tag} ({treatment}): {counts[views[0]]} shards, {n_rows:,} rows"
              + ("" if recovered is not None else "  [no path map registered]"), flush=True)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    # Disjointness is between parts, not within one. Compared as sets per part:
    # a path repeated inside a part is the suite's own duplication and is kept.
    sets, sized = [], []
    for (tag, _), arr in zip(parts, acc["path"]):
        if len(arr) and arr[0] != "":
            sets.append((tag, set(arr.tolist())))
            sized.append(tag)
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            shared = sets[i][1] & sets[j][1]
            if shared:
                raise SystemExit(
                    f"parts {sets[i][0]!r} and {sets[j][0]!r} share "
                    f"{len(shared)} image paths; a row would be scored twice")
    if len(sized) < len(parts):
        print(f"  WARNING: {len(parts) - len(sized)} part(s) carry no path map; "
              f"disjointness was checked on the rest only", flush=True)
    seen = out["path"]
    real = seen[seen != ""]
    out["unique_paths"] = len(np.unique(real)) if len(real) else 0
    print(f"  rows {len(out['y']):,} over {out['unique_paths']:,} distinct files "
          f"({len(real) - out['unique_paths']:,} appear in more than one benchmark)",
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.environ.get("RSI_RUN", "run_output"))
    ap.add_argument("--candidate", default="cand_i3028_s1_0")
    ap.add_argument("--arm", required=True, help="label for the output files")
    ap.add_argument("--parts", required=True, help="tag:treatment,tag:treatment")
    ap.add_argument("--views", default="", help="override the program's view set")
    ap.add_argument("--backbone", default="dinov3_h16")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect-dev-auc", type=float, default=0.9969)
    ap.add_argument("--expect-dev-bacc", type=float, default=0.9737)
    ap.add_argument("--expect-threshold", type=float, default=-0.6902)
    args = ap.parse_args()

    parts = [tuple(p.split(":", 1)) for p in args.parts.split(",")]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from harness.evaluate import fit_threshold
    from harness.features import load_backbone
    from harness.t2 import _backbone_module, extract_with
    from programs.detector_program import (DetectorProgram, FeatureBundle,
                                           ProgramContext)

    run = args.run
    cls = load_program(f"{run}/programs/{args.candidate}.py", args.candidate)
    want = tuple(getattr(cls, "views", ("raw",)))
    declared = tuple(dict.fromkeys((*want, "raw")))
    views = tuple(v.strip() for v in args.views.split(",") if v.strip()) or declared
    dropped = [v for v in declared if v not in views]
    print(f"arm {args.arm}  program {args.candidate}\n  declared {declared}  scoring with {views}"
          + (f"  (dropped {dropped})" if dropped else ""), flush=True)

    adapter = f"{run}/logs/states/{args.candidate}_adapter"
    bb = load_backbone(args.backbone, device="cuda")
    if os.path.isdir(adapter):
        from peft import PeftModel
        # rn50 arms fully fine-tune the backbone and store a state dict, not a
        # LoRA adapter; PeftModel on that directory fails for want of
        # adapter_config.json. Same dispatch as harness/adapter_cache.py.
        try:
            from harness.t2 import FullFineTuned
        except ImportError:
            FullFineTuned = None
        if FullFineTuned is not None and FullFineTuned.is_full(adapter):
            merged = FullFineTuned.from_pretrained(_backbone_module(bb), adapter).base
            merged = merged.eval().requires_grad_(False)
            print("  full fine-tune state dict loaded (no LoRA merge)", flush=True)
        else:
            merged = PeftModel.from_pretrained(_backbone_module(bb), adapter)
            merged = merged.merge_and_unload().eval().requires_grad_(False)
        for cell in (bb.forward.__closure__ or ()):
            if isinstance(cell.cell_contents, torch.nn.Module):
                cell.cell_contents = merged
                break
        print(f"  adapter merged: {adapter}", flush=True)
    elif str(getattr(cls, "tier", "")) == "T2":
        # A T2 candidate with no adapter on disk is a missing artefact, not a
        # frozen backbone. Scoring it would silently report the base model's
        # numbers under the adapted candidate's name.
        raise SystemExit(f"{args.candidate} declares tier T2 but {adapter} does not exist")
    else:
        print(f"  FROZEN backbone: no adapter at {adapter} "
              f"(tier {getattr(cls, 'tier', '?')})", flush=True)

    man = f"{run}/data/manifests"
    tr = pd.read_parquet(f"{man}/split_train.parquet").sort_values(
        ["leaf", "shard", "idx"]).reset_index(drop=True)
    dv = pd.read_parquet(f"{man}/split_dev.parquet").sort_values(
        ["leaf", "shard", "idx"]).reset_index(drop=True)
    if len(tr) != 20000:
        raise SystemExit(f"expected the frozen 20,000-row training split, got {len(tr)}")
    probe = cls(ProgramContext(args.backbone, bb.dim, args.seed))
    op = getattr(probe, "train_image_op", None)
    if getattr(probe, "synth_plan", None):
        # harness/t2.adapt_backbone: pair ids at -1, _run_synth_plan under the
        # run seed, rows appended after the sorted base, pair ids stamped back,
        # `_synth` carried. The bound (identity) op is kept: the fixed
        # extract_with only synthesises on the image-op branch.
        from harness.t1 import _run_synth_plan

        class _Quota:
            synth_used, synth_quota = 0, 10 ** 9
            def take_synth(self, n, depth=1):
                self.synth_used += n
        tr = tr.copy()
        tr["_pair_id"] = -1
        extra = _run_synth_plan(probe, tr, _Quota(), args.seed)
        tr = pd.concat([tr, extra], ignore_index=True)
        src_ids = extra["_pair_id"].to_numpy()
        ok_ids = (src_ids >= 0) & (src_ids < len(tr) - len(extra))
        tr.loc[src_ids[ok_ids], "_pair_id"] = src_ids[ok_ids]
        tr = tr.assign(_synth=tr.get("_synth"))
        print(f"  synth plan: {len(extra)} rows appended ({int(ok_ids.sum())} reals paired); "
              f"train manifest {len(tr)}", flush=True)
    elif getattr(op, "__func__", None) is DetectorProgram.train_image_op:
        op = None
    t0 = time.time()
    train = extract_with(bb, tr, declared, "cuda", image_op=op, seed=args.seed)
    devb = extract_with(bb, dv, declared, "cuda", seed=args.seed)
    print(f"  train n={len(train)} dev n={len(devb)} in {(time.time()-t0)/60:.1f} min", flush=True)

    prog = cls(ProgramContext(args.backbone, train.dim, args.seed))
    prog.fit(train)
    thr = fit_threshold(train.y, prog.score(train))
    ds = prog.score(devb)
    dev_auc, dev_bacc = _auc(devb.y, ds), _bal(devb.y, ds, thr)
    reproduced = (abs(dev_auc - args.expect_dev_auc) < 5e-4
                  and abs(dev_bacc - args.expect_dev_bacc) < 5e-4
                  and abs(thr - args.expect_threshold) < 5e-3)
    print(f"  dev AUROC={dev_auc:.4f} bACC={dev_bacc:.4f} thr={thr:.4f}  "
          f"(archive {args.expect_dev_auc}/{args.expect_dev_bacc}/{args.expect_threshold}) "
          f"reproduced={reproduced}", flush=True)

    if os.environ.get("RSI_WAIT_PARTS"):
        # Started while extraction is still writing: wait until every tag has all
        # its registered shards for every view, then read. read_parts refuses
        # partial tags, so starting early can only cost waiting, never a mix.
        while True:
            missing = [(t, v) for t, _ in parts for v in views
                       if len(glob.glob(f"{FEATS}/{t}_shard*__{args.backbone}__{v}.npz"))
                       != PART_MANIFESTS[t][1]]
            if not missing:
                break
            print(f"  waiting for {len(missing)} tag/view shard sets, e.g. {missing[0]}", flush=True)
            time.sleep(120)
    d = read_parts(parts, views, args.backbone)
    Fv = {v: d[f"F:{v}"] for v in views}
    m_all = np.logical_and.reduce([d[f"ok:{v}"] for v in views])
    y, gen, bench, treat = d["y"], d["gen"], d["bench"], d["treat"]
    print(f"  rows {len(y):,}  scorable {int(m_all.sum()):,} "
          f"({100*m_all.mean():.1f}%)", flush=True)

    full = {os.path.basename(f)[:-8]: len(pd.read_parquet(f, columns=["label"]))
            for f in sorted(glob.glob(os.path.join(os.environ.get("RSI_EVAL_MANIFESTS", "eval_output/manifests"), "*.parquet")))}

    def score(sel):
        n = int(sel.sum())
        if n == 0:
            return None
        sub = FeatureBundle(
            F=Fv[views[0]][sel], y=y[sel],
            groups=np.where(y[sel] == 1, gen[sel],
                            np.array([f"real:{b}" for b in bench[sel]], dtype=object)),
            generator=gen[sel], fmt=np.full(n, "NA", dtype=object),
            width=np.zeros(n, dtype=int), height=np.zeros(n, dtype=int),
            backbone=f"{args.backbone}+lora",
            views={v: Fv[v][sel] for v in views})
        s = prog.score(sub)
        return {"n": n, "auroc": round(_auc(sub.y, s), 4),
                "bacc": round(_bal(sub.y, s, thr), 4),
                "acc": round(_acc(sub.y, s, thr), 4)}

    # Optional per-row export (benchmark x generator breakdowns). Scores every
    # scorable row once with the same program, head and threshold as below.
    dump = os.environ.get("RSI_DUMP_ROWS")
    if dump:
        n = int(m_all.sum())
        sub = FeatureBundle(
            F=Fv[views[0]][m_all], y=y[m_all],
            groups=np.where(y[m_all] == 1, gen[m_all],
                            np.array([f"real:{b}" for b in bench[m_all]], dtype=object)),
            generator=gen[m_all], fmt=np.full(n, "NA", dtype=object),
            width=np.zeros(n, dtype=int), height=np.zeros(n, dtype=int),
            backbone=f"{args.backbone}+lora",
            views={v: Fv[v][m_all] for v in views})
        s_all = prog.score(sub)
        pd.DataFrame({"path": d["path"][m_all], "benchmark": bench[m_all].astype(str),
                      "generator": gen[m_all].astype(str), "label": y[m_all].astype(int),
                      "treatment": treat[m_all].astype(str), "score": s_all.astype(float),
                      "threshold": float(thr)}).to_parquet(dump, index=False)
        print(f"  dumped {n:,} scored rows to {dump}", flush=True)

    rows = []
    print(f"\n{'benchmark':24s} {'n':>8s} {'n_full':>8s} {'cover':>6s} {'AUROC':>7s} "
          f"{'bACC':>7s} {'ACC':>7s} | per-treatment")
    for b in sorted(set(bench[m_all].tolist())):
        sel = (bench == b) & m_all
        r = score(sel)
        nf = full.get(str(b), 0)
        per = {}
        for t in sorted(set(treat[sel].tolist())):
            per[t] = score(sel & (treat == t))
        rows.append({"benchmark": str(b), "n_full": nf,
                     "coverage": round(r["n"] / nf, 4) if nf else None,
                     **r, "by_treatment": per})
        extra = "  ".join(f"{t}: n={v['n']} AUC={v['auroc']:.4f} bACC={v['bacc']:.4f}"
                          for t, v in per.items())
        print(f"{str(b):24s} {r['n']:8d} {nf:8d} {r['n']/nf if nf else 0:6.1%} "
              f"{r['auroc']:7.4f} {r['bacc']:7.4f} {r['acc']:7.4f} | {extra}", flush=True)

    tab = pd.DataFrame([{k: v for k, v in r.items() if k != "by_treatment"} for r in rows])
    keep = tab[~tab.benchmark.isin(["DDA-COCO", "ForenSynths"])]
    print("-" * 118)
    print(f"{'macro, 11 surfaces':24s} {tab.n.sum():8d} {tab.n_full.sum():8d} "
          f"{tab.n.sum()/tab.n_full.sum():6.1%} {tab.auroc.mean():7.4f} "
          f"{tab.bacc.mean():7.4f} {tab.acc.mean():7.4f}")
    print(f"{'macro, 9 comparable':24s} {keep.n.sum():8d} {keep.n_full.sum():8d} "
          f"{keep.n.sum()/keep.n_full.sum():6.1%} {keep.auroc.mean():7.4f} "
          f"{keep.bacc.mean():7.4f} {keep.acc.mean():7.4f}")

    stem = f"{OUT}/coverage_{args.arm}_{args.candidate}"
    tab.to_csv(stem + ".csv", index=False)
    json.dump({"arm": args.arm, "candidate": args.candidate, "parts": parts,
               "views_declared": list(declared), "views_scored": list(views),
               "threshold": thr, "dev_auroc": dev_auc, "dev_bacc": dev_bacc,
               "refit_reproduced_archive": bool(reproduced),
               "rows": int(len(y)), "scorable": int(m_all.sum()),
               "unique_paths": int(d.get("unique_paths", 0)),
               "per_benchmark": rows}, open(stem + ".json", "w"), indent=2)
    print(f"wrote {stem}.{{csv,json}}")


if __name__ == "__main__":
    main()
