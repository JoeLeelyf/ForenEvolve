#!/usr/bin/env python3
"""ForenEvolve detector: DINOv3-ViT-H+/16 + LoRA (r=8) + a linear readout over three views.

    python inference.py img1.jpg img2.png ...            # prints one line per image
    python inference.py --base /path/to/dinov3-vith16plus-pretrain-lvd1689m img.jpg
    python inference.py --head head_search_archive.json img.jpg

Output per image: `score` (higher = more likely AI-generated), the frozen `threshold`, and the
decision `fake` = score >= threshold. The score is a linear decision value, not a probability.

The pipeline is the one the paper's 12-benchmark evaluation used:
  RGB decode (no EXIF rotation) -> if the short side is < 448, bicubic upscale it to 448
  -> three 224x224 centre crops: raw; scale_half (whole image downscaled 2x, bicubic);
     resize224 (short side resized to 224, bicubic)
  -> /255, ImageNet mean/std -> DINOv3-H+ with the merged LoRA, FP32 -> pooler_output
  -> L2-normalise each view, average the three, L2-normalise -> score = w.x + b
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_ID = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
CROP, MIN_SHORT = 224, 448
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
Image.MAX_IMAGE_PIXELS = None


def _short_to(im: Image.Image, target: int) -> Image.Image:
    s = target / min(im.size)
    return im.resize((max(target, round(im.width * s)), max(target, round(im.height * s))), Image.BICUBIC)


def _centre_crop(im: Image.Image) -> np.ndarray:
    w, h = im.size
    l, t = (w - CROP) // 2, (h - CROP) // 2
    return np.asarray(im.crop((l, t, l + CROP, t + CROP)), dtype=np.uint8)


def views(path: str) -> np.ndarray:
    """(3, 224, 224, 3) uint8: raw, scale_half, resize224 -- the order the head was fitted in."""
    im = Image.open(path).convert("RGB")
    if min(im.size) < MIN_SHORT:
        im = _short_to(im, MIN_SHORT)
    raw = _centre_crop(im)
    half = _centre_crop(im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BICUBIC))
    r224 = im if min(im.size) == CROP else _short_to(im, CROP)
    return np.stack([raw, half, _centre_crop(r224)])


def load_model(base: str, adapter: str, device: str):
    from peft import PeftModel
    from transformers import AutoModel

    if not os.path.isdir(base):
        try:  # ModelScope mirror first, then the Hugging Face hub id as given
            from modelscope import snapshot_download
            base = snapshot_download(base)
        except Exception:  # noqa: BLE001
            pass
    model = AutoModel.from_pretrained(base, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def score(model, head: dict, paths: list[str], device: str, batch: int = 16) -> np.ndarray:
    w = torch.tensor(head["w"], dtype=torch.float32, device=device)
    b = float(head["b"])
    out = []
    for i in range(0, len(paths), batch):
        v = torch.from_numpy(np.stack([views(p) for p in paths[i:i + batch]]))  # (B, 3, H, W, C)
        n = v.shape[0]
        x = v.view(n * 3, CROP, CROP, 3).permute(0, 3, 1, 2).float().div(255.0)
        x = ((x - MEAN) / STD).to(device)
        f = model(pixel_values=x).pooler_output.float().view(n, 3, -1)
        f = torch.nn.functional.normalize(f, dim=-1).mean(dim=1)
        f = torch.nn.functional.normalize(f, dim=-1)
        out.append((f @ w + b).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("images", nargs="+")
    ap.add_argument("--base", default=BASE_ID, help="DINOv3-H+/16 checkpoint: local dir, ModelScope or HF id")
    ap.add_argument("--adapter", default=os.path.join(HERE, "adapter"))
    ap.add_argument("--head", default=os.path.join(HERE, "head.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    head = json.load(open(args.head))
    model = load_model(args.base, args.adapter, args.device)
    s = score(model, head, args.images, args.device, args.batch)
    for p, v in zip(args.images, s):
        print(json.dumps({"image": p, "score": round(float(v), 6), "threshold": head["threshold"],
                          "fake": bool(v >= head["threshold"])}))


if __name__ == "__main__":
    main()
