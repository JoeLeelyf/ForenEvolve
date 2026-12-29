"""Build a search dataset (split_train / split_dev manifests) from image folders.

    python method/scripts/build_folder_dataset.py --list images.csv \
        --dev-generators midjourney,sdxl --train-rows 200 --out /data/mydataset

The public entry point for running ForenEvolve on your own images. It replaces
the internal MDS/OpenFake path (`scan_pool.py` -> `build_manifests.py` ->
`prepare_research_data.py`) with one step over loose files.

Input: a CSV/parquet with one row per image and columns

    path        image file
    label       0 real / 1 fake
    generator   fake: generator family; real: its source (e.g. "laion", "coco")

or ``--root DIR`` with the layout ``DIR/<0_real|1_fake>/<generator>/*.jpg``.

What it enforces, because `harness/experiment.dataset_identity` refuses
anything else:

* **group-disjoint split.** Whole fake generators in ``--dev-generators`` go
  to dev; reals are split by source so no real source appears on both sides.
  A random split lets the detector memorise a generator's decoder
  fingerprint and report it as generalisation.
* **balanced training rows** (``--train-rows`` even, half per label), drawn
  proportionally per group.
* **valid rows only.** Every image must decode and have a short side of at
  least 448 px, so the ``scale_half`` view (2x downscale, then a 224 crop)
  keeps every training row.
* **content-disjoint.** SHA-256 of the file bytes; duplicates and train/dev
  overlaps are dropped.

Output ``<out>/manifests/split_{train,dev}.parquet`` with the columns the
harness reads: ``path, leaf, shard, idx, label, generator, fmt, width, height,
sha256``. ``leaf`` is the real-image group key (``<source>`` for reals, the
generator for fakes); images are read from ``path``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MIN_SHORT_SIDE = 448
EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif")


def from_root(root: Path) -> pd.DataFrame:
    rows = []
    for lab_dir, label in (("0_real", 0), ("1_fake", 1)):
        base = root / lab_dir
        if not base.is_dir():
            continue
        for gen in sorted(p for p in base.iterdir() if p.is_dir()):
            for f in sorted(gen.rglob("*")):
                if f.suffix.lower() in EXT:
                    rows.append({"path": str(f.resolve()), "label": label, "generator": gen.name})
    return pd.DataFrame(rows)


def probe(path: str) -> dict | None:
    try:
        data = Path(path).read_bytes()
        with Image.open(path) as im:
            fmt = im.format or "NA"
            im.convert("RGB").load()
            w, h = im.size
    except Exception:  # noqa: BLE001 -- undecodable file: excluded and counted
        return None
    return {"fmt": fmt, "width": w, "height": h, "sha256": hashlib.sha256(data).hexdigest()}


def proportional(frame: pd.DataFrame, n: int, key: str, rng) -> pd.DataFrame:
    """n rows, quota per `key` group proportional to its size (largest remainder)."""
    if len(frame) < n:
        raise SystemExit(f"need {n} rows, only {len(frame)} eligible")
    counts = frame[key].value_counts().sort_index()
    quotas = counts / counts.sum() * n
    take = np.floor(quotas).astype(int)
    for g in (quotas - take).sort_values(ascending=False, kind="stable").index[: n - take.sum()]:
        take[g] += 1
    parts = [frame[frame[key] == g].sample(n=int(k), random_state=int(rng.integers(2**31)))
             for g, k in take.items() if k]
    return pd.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--list", type=Path, help="CSV or parquet with path,label,generator")
    src.add_argument("--root", type=Path, help="folder with 0_real/<src>/ and 1_fake/<gen>/")
    ap.add_argument("--dev-generators", required=True,
                    help="comma-separated fake generators held out for dev")
    ap.add_argument("--dev-real-sources", default="",
                    help="comma-separated real sources for dev (default: reals paired with "
                         "the dev generators if named 'real:<gen>', else a hash split)")
    ap.add_argument("--train-rows", type=int, required=True, help="even; half real, half fake")
    ap.add_argument("--dev-rows", type=int, default=0, help="cap on dev rows (0 = all eligible)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.train_rows % 2:
        raise SystemExit("--train-rows must be even")
    if (args.out / "manifests").exists():
        raise SystemExit(f"{args.out}/manifests already exists")

    if args.list:
        pool = (pd.read_parquet(args.list) if args.list.suffix == ".parquet"
                else pd.read_csv(args.list))
    else:
        pool = from_root(args.root)
    missing = {"path", "label", "generator"} - set(pool.columns)
    if missing:
        raise SystemExit(f"input lacks columns {sorted(missing)}")
    pool = pool[["path", "label", "generator"]].copy()
    pool["label"] = pool.label.astype(int)
    pool["generator"] = pool.generator.astype(str)

    dev_gens = {g.strip() for g in args.dev_generators.split(",") if g.strip()}
    fakes_present = set(pool.loc[pool.label == 1, "generator"])
    if not dev_gens <= fakes_present:
        raise SystemExit(f"unknown dev generators: {sorted(dev_gens - fakes_present)}")
    real_sources = sorted(set(pool.loc[pool.label == 0, "generator"]))
    if args.dev_real_sources:
        dev_reals = {s.strip() for s in args.dev_real_sources.split(",") if s.strip()}
    else:
        dev_reals = {s for s in real_sources if s.removeprefix("real:") in dev_gens}
        if not dev_reals:
            dev_reals = {s for s in real_sources
                         if int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 5 == 0}
    if not dev_reals or dev_reals == set(real_sources):
        raise SystemExit("need at least one real source on each side of the split; "
                         "use --dev-real-sources")

    print(f"probing {len(pool)} images ...", flush=True)
    meta = [probe(p) for p in pool.path]
    ok = np.array([m is not None for m in meta])
    pool = pool[ok].reset_index(drop=True)
    pool = pd.concat([pool, pd.DataFrame([m for m in meta if m is not None])], axis=1)
    small = pool[["width", "height"]].min(axis=1) < MIN_SHORT_SIDE
    pool = pool[~small].drop_duplicates("sha256").reset_index(drop=True)
    pool["leaf"] = pool.generator
    pool["shard"] = 0

    is_dev = np.where(pool.label == 1, pool.generator.isin(dev_gens), pool.generator.isin(dev_reals))
    dev, train_pool = pool[is_dev], pool[~is_dev]
    train_pool = train_pool[~train_pool.sha256.isin(set(dev.sha256))]

    rng = np.random.default_rng(args.seed)
    half = args.train_rows // 2
    train = pd.concat([proportional(train_pool[train_pool.label == y], half, "generator", rng)
                       for y in (0, 1)])
    if args.dev_rows and len(dev) > args.dev_rows:
        dev = pd.concat([proportional(dev[dev.label == y], args.dev_rows // 2, "generator", rng)
                         for y in (0, 1)])

    (args.out / "manifests").mkdir(parents=True)
    cols = ["path", "leaf", "shard", "idx", "label", "generator", "fmt", "width", "height", "sha256"]
    report = {"seed": args.seed, "input_rows": int(len(ok)), "undecodable": int((~ok).sum()),
              "short_side_below_448": int(small.sum()), "dev_generators": sorted(dev_gens),
              "dev_real_sources": sorted(dev_reals)}
    for name, frame in (("train", train), ("dev", dev)):
        # Sorted by (leaf, shard, idx): feature caches are written in this
        # order, and the harness checks the two line up row for row.
        frame = frame.sort_values(["leaf", "path"]).reset_index(drop=True)
        frame["idx"] = frame.groupby("leaf").cumcount()
        frame = frame.sort_values(["leaf", "shard", "idx"]).reset_index(drop=True)
        frame[cols].to_parquet(args.out / "manifests" / f"split_{name}.parquet", index=False)
        report[name] = {"rows": int(len(frame)),
                        "labels": {str(k): int(v) for k, v in frame.label.value_counts().items()},
                        "groups": {str(k): int(v) for k, v in frame.leaf.value_counts().items()}}
    (args.out / "manifests" / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"\nnext: python method/scripts/extract_features.py --manifest-dir {args.out}/manifests "
          f"--out-dir {args.out}/feats --views raw,scale_half,resize224")


if __name__ == "__main__":
    main()
