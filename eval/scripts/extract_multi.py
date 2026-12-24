#!/usr/bin/env python3
"""Full-coverage feature extraction for several adapted backbones in one decode pass.

    extract_multi.py --manifest abl_ge448.parquet --to 0 --gpu 3 --shard 0 --n-shards 8 \
        --models safe_n=/runs/A/logs/states/recipe_safe_adapter,effort_n=...

The per-image pipeline is `fullset-eval-20260919/extract_resized.py::ResizedSet`
verbatim -- optional short-side resize to `--to` (bicubic) applied to the whole
image first, then per view: 2x bicubic downscale for scale_half, 224 centre crop,
drop (ok=0) rather than upscale if the crop cannot be taken. The difference is
that each image is decoded once and both views are cut from the same decode,
then every model in `--models` sees the same batch; the BCE extraction decoded
each image once per view and ran one model at a time.

Output files are named and laid out exactly as extract_resized.py writes them
(`{tag}_shard{NN}__{backbone}__{view}.npz` with F fp16, y, ok, generator,
benchmark, path), so score_coverage reads them unchanged.

`--tf32` allows TF32 matmuls. The earlier full-coverage runs were strict FP32
(no TF32 flag was ever set); the effect is measured, not assumed -- see the
precision check in log.md.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

Image.MAX_IMAGE_PIXELS = None


class MultiViewSet(Dataset):
    def __init__(self, rows, crop, view_specs, via=0, to=0):
        self.rows = rows.reset_index(drop=True)
        self.crop, self.view_specs, self.via, self.to = crop, view_specs, via, to

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def _short_to(im, target):
        s = target / min(im.size)
        return im.resize((max(target, round(im.width * s)),
                          max(target, round(im.height * s))), Image.BICUBIC)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        lab = int(row["label"])
        k = len(self.view_specs)
        out = torch.zeros(k, 3, self.crop, self.crop, dtype=torch.uint8)
        ok = torch.zeros(k, dtype=torch.uint8)
        try:
            base = Image.open(row["path"]).convert("RGB")
            if self.via:
                base = self._short_to(base, self.via)
            if self.to:
                base = self._short_to(base, self.to)
        except Exception:  # noqa: BLE001 -- unreadable file: ok=0 on every view, as ResizedSet
            return out, lab, ok
        for j, (downscale, resize_short) in enumerate(self.view_specs):
            try:
                im = base
                if downscale > 1:
                    im = im.resize((max(1, im.width // downscale),
                                    max(1, im.height // downscale)), Image.BICUBIC)
                if resize_short and min(im.size) != resize_short:
                    im = self._short_to(im, resize_short)
                w, h = im.size
                if min(w, h) < self.crop:
                    continue
                l, t = (w - self.crop) // 2, (h - self.crop) // 2
                arr = np.asarray(im.crop((l, t, l + self.crop, t + self.crop)), dtype=np.uint8).copy()
                out[j] = torch.from_numpy(arr).permute(2, 0, 1)
                ok[j] = 1
            except Exception:  # noqa: BLE001
                continue
        return out, lab, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models", required=True, help="tag=adapter_dir[,tag=adapter_dir...]")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--backbone", default="dinov3_h16")
    ap.add_argument("--views", default="raw,scale_half")
    ap.add_argument("--via", type=int, default=0)
    ap.add_argument("--to", type=int, default=448)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N rows of the shard only (precision check)")
    ap.add_argument("--part", type=int, default=-1,
                    help="contiguous sub-slice of the shard (with --n-parts); output goes to parts/ for merge_parts.py")
    ap.add_argument("--n-parts", type=int, default=1)
    ap.add_argument("--feats", default="eval_output/feats")
    ap.add_argument("--code", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "method")),
                    help="harness tree providing load_backbone / view tables")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, args.code)
    torch.backends.cuda.matmul.allow_tf32 = bool(args.tf32)
    torch.backends.cudnn.allow_tf32 = True  # PyTorch default; the FP32 runs had it too
    from harness.features import CROP, CROP_VIEWS, GPU_VIEWS, RESIZE_VIEWS, load_backbone
    from harness.t2 import _backbone_module
    from peft import PeftModel

    allrows = pd.read_parquet(args.manifest)
    n = len(allrows)
    lo, hi = n * args.shard // args.n_shards, n * (args.shard + 1) // args.n_shards
    rows = allrows.iloc[lo:hi].reset_index(drop=True)
    if args.limit:
        rows = rows.iloc[:args.limit].reset_index(drop=True)
    suffix = ""
    if args.part >= 0:
        m = len(rows)
        rows = rows.iloc[m * args.part // args.n_parts:m * (args.part + 1) // args.n_parts].reset_index(drop=True)
        suffix = f"_part{args.part:02d}of{args.n_parts:02d}"
        args.feats = os.path.join(args.feats, "parts")
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    models = [tuple(m.split("=", 1)) for m in args.models.split(",")]
    print(f"[shard {args.shard}/{args.n_shards}] gpu={args.gpu} rows={len(rows)} ({lo}:{hi}) "
          f"to={args.to} views={views} tf32={args.tf32} models={[t for t, _ in models]}", flush=True)

    os.makedirs(args.feats, exist_ok=True)
    todo = [(tag, ad) for tag, ad in models
            if not all(os.path.exists(f"{args.feats}/{tag}_shard{args.shard:02d}{suffix}__{args.backbone}__{v}.npz")
                       for v in views)]
    if not todo:
        print("  all outputs present", flush=True)
        return
    nets = []
    for tag, adapter in todo:
        bb = load_backbone(args.backbone)
        if adapter and adapter != "none":
            merged = PeftModel.from_pretrained(_backbone_module(bb), adapter)
            merged = merged.merge_and_unload().eval().requires_grad_(False)
            for cell in (bb.forward.__closure__ or ()):
                if isinstance(cell.cell_contents, torch.nn.Module):
                    cell.cell_contents = merged
                    break
            print(f"  {tag}: adapter merged: {adapter}", flush=True)
        else:
            print(f"  {tag}: FROZEN backbone", flush=True)
        nets.append((tag, bb))
    mean = torch.tensor(nets[0][1].mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(nets[0][1].std, device="cuda").view(1, 3, 1, 1)

    specs = [(CROP_VIEWS.get(v, 1), RESIZE_VIEWS.get(v, 0)) for v in views]
    ds = MultiViewSet(rows, CROP, specs, via=args.via, to=args.to)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                    shuffle=False, pin_memory=True, prefetch_factor=4 if args.workers else None)
    feats = {(t, v): [] for t, _ in nets for v in views}
    oks = {v: [] for v in views}
    ys, seen, t0, last = [], 0, time.time(), time.time()
    with torch.no_grad():
        for x, y, ok in dl:
            x = x.to("cuda", non_blocking=True).float().div_(255.0)
            for j, v in enumerate(views):
                gv = GPU_VIEWS.get(v, lambda t: t)
                xv = (gv(x[:, j].contiguous()) - mean) / std
                for tag, bb in nets:
                    feats[(tag, v)].append(bb.forward(xv).half().cpu().numpy())
                oks[v].append(ok[:, j].numpy().astype(bool))
            ys.append(y.numpy())
            seen += len(y)
            if time.time() - last > 60:
                last = time.time()
                print(f"  {seen}/{len(rows)} {seen / (last - t0):.1f} img/s", flush=True)
    y_all = np.concatenate(ys)
    for tag, _ in nets:
        for v in views:
            out = f"{args.feats}/{tag}_shard{args.shard:02d}{suffix}__{args.backbone}__{v}.npz"
            np.savez(out + ".tmp.npz", F=np.concatenate(feats[(tag, v)]), y=y_all,
                     ok=np.concatenate(oks[v]),
                     generator=rows["generator"].to_numpy(dtype=object),
                     benchmark=rows["benchmark"].to_numpy(dtype=object),
                     path=rows["path"].to_numpy(dtype=object))
            os.replace(out + ".tmp.npz", out)
    dt = time.time() - t0
    print(f"  done {len(rows)} rows x {len(nets)} models in {dt / 60:.1f}m "
          f"({len(rows) / dt:.1f} img/s); valid "
          + " ".join(f"{v}={int(np.concatenate(oks[v]).sum())}" for v in views), flush=True)


if __name__ == "__main__":
    main()
