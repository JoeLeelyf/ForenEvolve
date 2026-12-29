"""Cache frozen-backbone features for split_train / split_dev, one file per view.

    python method/scripts/extract_features.py \
        --manifest-dir /data/mydataset/manifests --out-dir /data/mydataset/feats \
        --views raw,scale_half,resize224 --device cuda:0

Writes ``split_{train,dev}__<backbone>[__<view>].npz`` with keys
``F, y, ok, leaf, generator, fmt, width, height`` in (leaf, shard, idx) order,
which is the layout `harness/experiment.dataset_identity` and
`harness/inner_loop.Workspace` read. This is what makes a T0 candidate cost
seconds: the backbone pass is paid once here, not per candidate.

Every view named in the experiment spec's ``dataset.views`` must be extracted,
and every *training* row must be valid in every view (``ok`` all true) or
`prepare` refuses the dataset. `build_folder_dataset.py` already drops images
whose short side is below 448 px, which is what ``scale_half`` needs.

Needs the backbone weights in ``DINOV3_HUGE`` (or ``--weights``).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--views", default="raw,scale_half,resize224")
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--backbone", default="dinov3_h16")
    ap.add_argument("--weights", default="", help="overrides DINOV3_HUGE")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.weights:
        os.environ["DINOV3_HUGE"] = args.weights

    from harness.features import ALL_VIEWS, CROP, extract, load_backbone

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    unknown = [v for v in views if v not in ALL_VIEWS]
    if unknown or "raw" not in views:
        raise SystemExit(f"views must include raw and come from {list(ALL_VIEWS)}; got {unknown}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bb = load_backbone(args.backbone, device=args.device)
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        manifest = pd.read_parquet(args.manifest_dir / f"split_{split}.parquet")
        for view in views:
            t0 = time.time()
            out = extract(manifest, bb, view=view, batch_size=args.batch_size,
                          workers=args.workers, device=args.device, crop=CROP)
            suffix = "" if view == "raw" else f"__{view}"
            path = args.out_dir / f"split_{split}__{args.backbone}{suffix}.npz"
            np.savez(path, **out)
            ok = out["ok"]
            print(f"{path.name}: shape={out['F'].shape} valid={int(ok.sum())}/{len(ok)} "
                  f"wall={time.time() - t0:.1f}s", flush=True)
            if split == "train" and not ok.all():
                print(f"  WARNING: {int((~ok).sum())} training rows invalid in view {view}; "
                      "prepare will refuse this dataset", flush=True)


if __name__ == "__main__":
    main()
