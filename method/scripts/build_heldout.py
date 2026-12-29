"""Build the held-out evaluator inputs (L3) for a search run.

    python method/scripts/build_heldout.py \
        --manifests eval_output/manifests/SynthWildX.parquet eval_output/manifests/WildRF.parquet \
        --n 1000 --out /data/heldout --extract --device cuda:0

The search scores every candidate on these collections and promotes on them,
so they are the selection surface, not a clean test set: keep a separate
benchmark the search never sees for the final number.

Input: benchmark manifests with columns ``path, label, generator`` (the output
of ``eval/scripts/build_eval_manifests.py`` has exactly these). Each manifest is
one collection, named after the file stem.

Output in ``--out`` (point the evaluator config's ``xdev_dir`` here):

    L3_manifest.parquet          path,label,generator,benchmark,l3_benchmark,leaf,shard,idx
    xdev_L3-<name>__<backbone>.npz   frozen raw features (with --extract)
    L3_manifest.json             draw parameters and per-collection counts

Requirements the harness enforces at scoring time:

* at least two collections with ``n >= 1000`` rows each -- the paired gate
  bootstraps over collections and skips smaller ones;
* each collection needs both labels, or AUROC/bACC are undefined.

Rows are drawn stratified over (generator, label) with a fixed seed and written
once; redrawing per candidate would make every promotion partly a coin flip
on the draw. Keep this directory outside the run workspace: the proposer's
file tools refuse paths outside it, which is what keeps these labels unseen.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pick(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratified draw of n rows over (generator, label)."""
    if len(df) <= n:
        return df
    rng = np.random.default_rng(seed)
    key = df["generator"].astype(str) + "\x00" + df["label"].astype(str)
    cells, inv = np.unique(key.to_numpy(), return_inverse=True)
    sizes = np.bincount(inv, minlength=len(cells))
    take = np.minimum(sizes, np.floor(sizes / sizes.sum() * n).astype(int))
    for c in np.argsort(-(sizes - take)):
        short = n - int(take.sum())
        if short <= 0:
            break
        take[c] += min(short, int(sizes[c] - take[c]))
    rows = [rng.choice(np.flatnonzero(inv == c), size=int(take[c]), replace=False)
            for c in range(len(cells)) if take[c] > 0]
    return df.iloc[np.sort(np.concatenate(rows))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifests", nargs="+", type=Path, required=True)
    ap.add_argument("--n", type=int, default=4000, help="rows per collection")
    ap.add_argument("--seed", type=int, default=20260915)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extract", action="store_true",
                    help="also write frozen raw features (needed for the run to discover the collections)")
    ap.add_argument("--backbone", default="dinov3_h16")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    parts, index = [], {}
    for path in args.manifests:
        name = path.stem
        df = pd.read_parquet(path)
        missing = {"path", "label", "generator"} - set(df.columns)
        if missing:
            raise SystemExit(f"{path} lacks columns {sorted(missing)}")
        sub = pick(df, args.n, args.seed).copy()
        if sub.label.nunique() < 2:
            raise SystemExit(f"{name}: needs both real and fake rows")
        sub["benchmark"] = sub.get("benchmark", name)
        sub["l3_benchmark"] = name
        # Images are addressed by `path`; the MDS columns exist only so the
        # extraction order is defined (sorted by leaf, shard, idx).
        sub["leaf"], sub["shard"], sub["idx"] = -1, -1, np.arange(len(sub))
        # Shortcut-audit columns; benchmark manifests do not carry them and the
        # audit reports "NA"/0 as uncomputable rather than as a clean check.
        for col, fill in (("fmt", "NA"), ("width", 0), ("height", 0)):
            if col not in sub.columns:
                sub[col] = fill
        parts.append(sub.reset_index(drop=True))
        index[name] = {"pool": int(len(df)), "n": int(len(sub)),
                       "real": int((sub.label == 0).sum()), "fake": int((sub.label == 1).sum())}
        flag = "" if len(sub) >= 1000 else "   (< 1000 rows: skipped by the paired gate)"
        print(f"{name:26s} pool={len(df):8d} n={len(sub):6d}{flag}")
    if sum(v["n"] >= 1000 for v in index.values()) < 2:
        print("WARNING: fewer than two collections with >= 1000 rows; every candidate "
              "will fail the paired gate", file=sys.stderr)
    allrows = pd.concat(parts, ignore_index=True)
    allrows.to_parquet(args.out / "L3_manifest.parquet", index=False)
    (args.out / "L3_manifest.json").write_text(json.dumps(
        {"n_per_collection": args.n, "seed": args.seed, "collections": index}, indent=2) + "\n")

    if args.extract:
        from harness.features import extract, load_backbone
        bb = load_backbone(args.backbone, device=args.device)
        for sub in parts:
            name = sub.l3_benchmark.iloc[0]
            out = extract(sub, bb, view="raw", batch_size=args.batch_size,
                          workers=args.workers, device=args.device)
            np.savez(args.out / f"xdev_L3-{name}__{args.backbone}.npz", **out)
            print(f"xdev_L3-{name}: valid={int(out['ok'].sum())}/{len(sub)}", flush=True)
    print(f"\nwrote {args.out}; evaluator config: "
          + json.dumps({"xdev_dir": str(args.out.resolve())}))


if __name__ == "__main__":
    main()
