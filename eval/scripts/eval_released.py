#!/usr/bin/env python3
"""Evaluate the released ForenEvolve detector on benchmark manifests.

This is the standalone reproduction path: it needs only the released model
(`model/adapter`, `model/head.json`), the official DINOv3-ViT-H+/16 checkpoint
and a manifest parquet per benchmark (columns: path, label, generator,
benchmark).  It does not use the search run directory, training manifests or
feature caches.

    python eval/scripts/eval_released.py \
        --manifest-dir eval_output/manifests \
        --base /path/to/dinov3-vith16plus-pretrain-lvd1689m \
        --out eval_output/released_eval.csv

The image protocol is the one in `model/inference.py` (and the paper's
12-benchmark table): RGB decode, short side < 448 upscaled to 448, three
224x224 centre crops (raw, scale_half, resize224), ImageNet normalisation>
DINOv3-H+ with the merged LoRA, L2-normalised three-view mean, linear head.
The threshold comes from `head.json` and is frozen.  No threshold is tuned on
any benchmark.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL_DIR = os.path.abspath(os.path.join(_HERE, "..", "..", "model"))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)
import inference as inf  # noqa: E402


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(np.argsort(s, kind="stable"))
    return float((order[y == 1].sum() - pos * (pos - 1) / 2) / (pos * neg))


def _bal_acc(y: np.ndarray, s: np.ndarray, thr: float) -> float:
    p = s >= thr
    if not (y == 1).any() or not (y == 0).any():
        return float("nan")
    return float(0.5 * (p[y == 1].mean() + (~p[y == 0]).mean()))


def _acc(y: np.ndarray, s: np.ndarray, thr: float) -> float:
    return float(((s >= thr) == (y == 1)).mean())


@torch.no_grad()
def _score_views(model, head: dict, v: np.ndarray, device: str) -> np.ndarray:
    """Score a stack of precomputed views (N, 3, 224, 224, 3) uint8.

    Same arithmetic as `inference.score`, without decoding paths a second time.
    """
    n = v.shape[0]
    w = torch.tensor(head["w"], dtype=torch.float32, device=device)
    b = float(head["b"])
    x = torch.from_numpy(v).view(n * 3, inf.CROP, inf.CROP, 3).permute(0, 3, 1, 2)
    x = x.float().div(255.0)
    x = ((x - inf.MEAN) / inf.STD).to(device)
    f = model(pixel_values=x).pooler_output.float().view(n, 3, -1)
    f = torch.nn.functional.normalize(f, dim=-1).mean(dim=1)
    f = torch.nn.functional.normalize(f, dim=-1)
    return (f @ w + b).cpu().numpy()


def score_manifest(model, head: dict, paths: list[str], device: str,
                   batch: int) -> np.ndarray:
    """Score paths; unreadable images come back as NaN, never as a fake number."""
    out = np.full(len(paths), np.nan, dtype=np.float64)
    for start in range(0, len(paths), batch):
        chunk = paths[start:start + batch]
        views, idx = [], []
        for i, p in enumerate(chunk):
            try:
                views.append(inf.views(p))
                idx.append(start + i)
            except Exception:  # noqa: BLE001 -- unreadable file: excluded, not scored
                continue
        if views:
            out[idx] = _score_views(model, head, np.stack(views), device)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest-dir", default=os.environ.get(
        "EVAL_MANIFESTS", "eval_output/manifests"))
    ap.add_argument("--manifest", default="", help="single manifest parquet; overrides --manifest-dir")
    ap.add_argument("--benchmark", default="", help="comma-separated benchmark names to score")
    ap.add_argument("--model-dir", default=_MODEL_DIR)
    ap.add_argument("--base", default=os.environ.get("DINO_BASE", inf.BASE_ID),
                    help="DINOv3-ViT-H+/16 checkpoint: local dir, ModelScope or HF id")
    ap.add_argument("--adapter", default="", help="default: <model-dir>/adapter")
    ap.add_argument("--head", default="", help="default: <model-dir>/head.json")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the frozen threshold in head.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0,
                    help="score only the first N rows of each manifest (smoke)")
    ap.add_argument("--out", default=os.environ.get(
        "EVAL_OUT_CSV", "eval_output/released_eval.csv"))
    args = ap.parse_args()

    adapter = args.adapter or os.path.join(args.model_dir, "adapter")
    head_path = args.head or os.path.join(args.model_dir, "head.json")
    head = json.load(open(head_path))
    thr = head["threshold"] if args.threshold is None else args.threshold

    if args.manifest:
        manifests = [args.manifest]
    else:
        manifests = sorted(glob.glob(os.path.join(args.manifest_dir, "*.parquet")))
    wanted = {s.strip() for s in args.benchmark.split(",") if s.strip()}
    if wanted:
        manifests = [m for m in manifests
                     if os.path.basename(m)[:-len(".parquet")] in wanted]
    if not manifests:
        raise SystemExit(f"no manifests found in {args.manifest_dir}")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    model = inf.load_model(args.base, adapter, args.device)

    rows = []
    for m in manifests:
        df = pd.read_parquet(m)
        bench = os.path.basename(m)[:-len(".parquet")]
        if args.limit:
            df = df.iloc[:args.limit].reset_index(drop=True)
        s = score_manifest(model, head, list(df.path), args.device, args.batch)
        ok = ~np.isnan(s)
        y = df.label.to_numpy()[ok]
        sc = s[ok]
        row = {
            "benchmark": bench, "n": int(len(df)), "n_scored": int(ok.sum()),
            "coverage": float(ok.mean()) if len(df) else float("nan"),
            "threshold": float(thr),
            "auroc": _auc(y, sc), "bacc": _bal_acc(y, sc, thr), "acc": _acc(y, sc, thr),
        }
        rows.append(row)
        print(f"{bench:24s} n={row['n']:>7d} scored={row['n_scored']:>7d} "
              f"AUROC={row['auroc']:.4f} bACC={row['bacc']:.4f} acc={row['acc']:.4f}",
              flush=True)

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    summary = {
        "head": head_path, "adapter": adapter, "base": args.base,
        "threshold": float(thr),
        "macro_mean": {k: float(out[k].mean()) for k in ("auroc", "bacc")} if len(out) else {},
        "benchmarks": rows,
    }
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nmacro AUROC={summary['macro_mean'].get('auroc', float('nan')):.4f} "
          f"bACC={summary['macro_mean'].get('bacc', float('nan')):.4f} "
          f"over {len(out)} benchmark(s) -> {args.out}")


if __name__ == "__main__":
    main()
