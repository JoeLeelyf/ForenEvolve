"""Extract frozen-backbone features for the full benchmarks, one GPU per shard.

    source env.sh && "$PY" scripts/eval_full_extract.py --shard 0 --n-shards 8 --gpu 0

Driven by `scripts/run_full_eval.sh`, which launches one of these per card.

544,769 images through DINOv3-H at six views. The shard split is **contiguous
rather than strided** because two of the eight benchmarks are parquet-backed: a
strided split would make every worker open every parquet file and hold its image
column in memory, while a contiguous one gives each worker a short run of files.

Everything lands under EVAL_OUT (see EVAL_FEATS / EVAL_MANIFESTS), outside the agent workspace. That is
not tidiness — `proposer/tools.py:_resolve` refuses paths outside the workspace,
so it is the mechanism that keeps these test sets unreadable by the search.
"""

from __future__ import annotations

import argparse
import glob
import io
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

Image.MAX_IMAGE_PIXELS = None

# The method tree (harness/, programs/) lives beside eval/ in this repo.
_METHOD = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "method"))
if _METHOD not in sys.path:
    sys.path.insert(0, _METHOD)

MANIFESTS = os.environ.get("EVAL_MANIFESTS", "eval_output/manifests")
FEATS = os.environ.get("EVAL_FEATS", "eval_output/feats")


class EvalSet(Dataset):
    """Centre crop at native scale from files or parquet rows.

    Same crop policy as the training cache (`harness/features.NativeCropSet`):
    no resize, centre crop at CROP, and images whose short side is below the
    crop are dropped rather than upscaled — upscaling would manufacture exactly
    the resampling traces the detector reads.
    """

    def __init__(self, rows: pd.DataFrame, crop: int, downscale: int = 1,
                 resize_short: int = 0):
        self.rows = rows.reset_index(drop=True)
        self.crop = crop
        self.downscale = downscale
        self.resize_short = resize_short
        self._pq_path = None
        self._pq_col = None

    def __len__(self) -> int:
        return len(self.rows)

    def _load(self, ref: str) -> Image.Image:
        if "::" not in ref:
            return Image.open(ref)
        path, idx = ref.rsplit("::", 1)
        if path != self._pq_path:
            # One file cached at a time. The image column of a single parquet is
            # up to a couple of GB; holding all twenty-one would not fit.
            col = "image_data" if "community_forensics" in path else "image"
            df = pd.read_parquet(path, columns=[col])
            self._pq_col = df[col].to_numpy()
            self._pq_path = path
        rec = self._pq_col[int(idx)]
        raw = rec["bytes"] if isinstance(rec, dict) else rec
        return Image.open(io.BytesIO(raw))

    def __getitem__(self, i: int):
        row = self.rows.iloc[i]
        lab = int(row["label"])
        blank = torch.zeros(3, self.crop, self.crop)
        try:
            im = self._load(row["path"]).convert("RGB")
            if self.downscale > 1:
                im = im.resize((max(1, im.width // self.downscale),
                                max(1, im.height // self.downscale)),
                               Image.BICUBIC)
            # This class is a third copy of the crop policy -- features.py has
            # CSVEvalSet and NativeCropSet, t1.py has OpCropSet -- and adding a
            # view to one of them leaves the others silently extracting `raw`
            # under the new name. That is what happened: every benchmark and L3
            # cache tagged resize224 held native crops, byte-identical to raw.
            if self.resize_short and min(im.size) != self.resize_short:
                s = self.resize_short / min(im.size)
                im = im.resize((max(self.resize_short, round(im.width * s)),
                                max(self.resize_short, round(im.height * s))),
                               Image.BICUBIC)
            w, h = im.size
            if min(w, h) < self.crop:
                return blank, lab, 0
            l, t = (w - self.crop) // 2, (h - self.crop) // 2
            arr = np.asarray(im.crop((l, t, l + self.crop, t + self.crop)),
                             dtype=np.uint8).copy()
            return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0, lab, 1
        except Exception:  # noqa: BLE001
            # A broken file costs its row, not the shard. It drops out of `ok`
            # and shows up as a smaller n, never as a silent zero vector.
            return blank, lab, 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-shards", type=int, default=8)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--backbone", default="dinov3_h16")
    ap.add_argument("--views", default="raw,vae_rec,highpass,scale_half,median_res,npr")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--manifest-file", default="",
                    help="one parquet to shard over, instead of globbing the "
                         "manifest directory. Used for the L3 layer, which is a "
                         "stratified cut across benchmarks and is not one of "
                         "them.")
    ap.add_argument("--only", default="",
                    help="comma-separated benchmark names; shard over just these")
    ap.add_argument("--tag", default="",
                    help="output filename prefix, e.g. 'new5'")
    ap.add_argument("--adapter", default="",
                    help="PEFT adapter directory. Loading one changes the "
                         "backbone, so the features written are NOT comparable "
                         "to the frozen-backbone caches -- always pair it with "
                         "a --tag that says so.")
    args = ap.parse_args()

    from harness.gpu import assert_free
    assert_free(args.gpu, what="benchmark extraction")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from harness.features import (CROP, CROP_VIEWS, GPU_VIEWS, RESIZE_VIEWS,
                                  load_backbone)

    # The shard boundary is a function of how many manifests are globbed, so
    # adding a benchmark renumbers every boundary. The 48 caches already on disk
    # were written under an eight-manifest split, and re-running with thirteen
    # would leave them in place (the skip below sees the file and moves on)
    # while the rows they are supposed to describe have shifted underneath.
    # `--only` gives a new batch its own row space and `--tag` its own filenames,
    # so the two generations never share a boundary.
    wanted = [s.strip() for s in args.only.split(",") if s.strip()]
    if args.manifest_file:
        paths = [args.manifest_file]
        wanted = []
    else:
        paths = sorted(glob.glob(f"{MANIFESTS}/*.parquet"))
    if wanted:
        by_name = {os.path.basename(p)[: -len(".parquet")]: p for p in paths}
        missing = [w for w in wanted if w not in by_name]
        if missing:
            raise SystemExit(f"no manifest for: {missing}; have {sorted(by_name)}")
        paths = [by_name[w] for w in wanted]
    dfs = [pd.read_parquet(p) for p in paths]
    allrows = pd.concat(dfs, ignore_index=True)
    if "l3_benchmark" in allrows.columns:
        # The L3 cut keeps its source benchmark under a separate name so the
        # stratification is auditable; downstream everything keys on `benchmark`.
        allrows["benchmark"] = allrows["l3_benchmark"]
    # Contiguous slice; see the module docstring for why not strided.
    n = len(allrows)
    lo = n * args.shard // args.n_shards
    hi = n * (args.shard + 1) // args.n_shards
    rows = allrows.iloc[lo:hi].reset_index(drop=True)
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    print(f"[{args.tag or 'all'} shard {args.shard}] gpu={args.gpu} "
          f"rows={len(rows)} ({lo}:{hi}) over {len(paths)} manifest(s) "
          f"views={views}", flush=True)

    os.makedirs(FEATS, exist_ok=True)
    bb = load_backbone(args.backbone)
    if args.adapter:
        # The adapted backbone has to see exactly the crop policy the frozen one
        # saw, or the comparison measures the pipeline rather than the adapter.
        # Only the weights change here; everything below is untouched.
        from peft import PeftModel

        from harness.t2 import _backbone_module
        base = _backbone_module(bb)
        merged = PeftModel.from_pretrained(base, args.adapter)
        merged = merged.merge_and_unload().eval().requires_grad_(False)
        # Rebind the closure cell the forward captured, so bb.forward runs the
        # adapted module rather than the base one it closed over.
        for cell in (bb.forward.__closure__ or ()):
            if isinstance(cell.cell_contents, torch.nn.Module):
                cell.cell_contents = merged
                break
        print(f"  adapter loaded and merged: {args.adapter}", flush=True)
    mean = torch.tensor(bb.mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(bb.std, device="cuda").view(1, 3, 1, 1)

    for view in views:
        pre = f"{args.tag}_" if args.tag else ""
        out_path = f"{FEATS}/{pre}shard{args.shard:02d}__{args.backbone}__{view}.npz"
        if os.path.exists(out_path):
            print(f"  [{view}] already done, skipping", flush=True)
            continue
        t0 = time.time()
        ds = EvalSet(rows, crop=CROP, downscale=CROP_VIEWS.get(view, 1),
                     resize_short=RESIZE_VIEWS.get(view, 0))
        dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                        shuffle=False, pin_memory=True,
                        prefetch_factor=4 if args.workers else None)
        gv = GPU_VIEWS.get(view, lambda t: t)
        feats, oks, ys, seen = [], [], [], 0
        with torch.no_grad():
            for x, y, ok in dl:
                x = gv(x.to("cuda", non_blocking=True))
                feats.append(bb.forward((x - mean) / std).half().cpu().numpy())
                oks.append(ok.numpy()); ys.append(y.numpy())
                seen += len(y)
                if seen % (args.batch_size * 40) < args.batch_size:
                    el = time.time() - t0
                    print(f"  [{view}] {seen}/{len(rows)} {seen/el:.0f} img/s "
                          f"eta {(len(rows)-seen)/max(seen/el,1e-9)/60:.0f}m", flush=True)
        np.savez(out_path,
                 F=np.concatenate(feats),
                 y=np.concatenate(ys),
                 ok=np.concatenate(oks).astype(bool),
                 generator=rows["generator"].to_numpy(dtype=object),
                 benchmark=rows["benchmark"].to_numpy(dtype=object))
        dt = time.time() - t0
        print(f"  [{view}] done {len(rows)} in {dt/60:.1f}m "
              f"({len(rows)/dt:.0f} img/s) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
