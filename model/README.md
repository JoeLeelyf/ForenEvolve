---
license: other
license_name: dinov3-license
license_link: https://ai.meta.com/resources/models-and-libraries/dinov3-license/
tasks:
- image-classification
frameworks:
- pytorch
base_model:
- facebook/dinov3-vith16plus-pretrain-lvd1689m
tags:
- ai-generated-image-detection
- aigc-detection
- image-forensics
- dinov3
- lora
---

# ForenEvolve: AI-generated image detector (DINOv3-ViT-H+/16 + LoRA)

A binary detector for AI-generated images. It is the best detector program found by **ForenEvolve**, an
LLM-agent search over detector programs: a LoRA adapter (rank 8) on the attention projections of the official
DINOv3-ViT-H+/16 backbone, trained on OpenFake-20K, read out by a linear head over three views of each image.

This repository contains only our weights (an 11 MB LoRA adapter and a 1280-d linear head). The backbone is the
unmodified official checkpoint [`facebook/dinov3-vith16plus-pretrain-lvd1689m`](https://modelscope.cn/models/facebook/dinov3-vith16plus-pretrain-lvd1689m),
downloaded separately (sha256 of the `model.safetensors` we trained on: `3e1d4d18…1d4d`, identical to the ModelScope copy).

## Quick start

```bash
pip install -r requirements.txt
modelscope download --model joeleelyf/ForenEvolve --local_dir ForenEvolve
python ForenEvolve/inference.py photo1.jpg generated.png          # base model is fetched from ModelScope
python ForenEvolve/inference.py --base /path/to/dinov3-vith16plus-pretrain-lvd1689m img.jpg   # or a local copy
```

Each image prints one JSON line: `score` (higher = more likely AI-generated), `threshold` (-0.6158) and
`fake = score >= threshold`. The score is a linear decision value, not a calibrated probability.

## Files

| File | What it is |
|---|---|
| `adapter/` | PEFT LoRA adapter: r=8, alpha=16, dropout 0, on `q_proj, k_proj, v_proj, o_proj` of all 32 blocks |
| `head.json` | Linear readout (`w` 1280-d, `b`) and the frozen decision threshold. **Produces the results below.** |
| `head_search_archive.json` | The readout as archived during the search. Same ranking (score correlation 1.000000), threshold −0.5957. |
| `inference.py` | Self-contained inference (`transformers` + `peft`), preprocessing identical to our evaluation |
| `training_program/cand_i3035_s1_0.py` | The searched program, for reference. It imports the ForenEvolve harness; to retrain this detector, run `method/scripts/retrain_release.py` in the [GitHub repository](https://github.com/JoeLeelyf/ForenEvolve). |
| `SHA256SUMS` | Checksums of every file above |

## How an image is scored

1. Decode to RGB (no EXIF rotation). If the short side is below 448 px, upscale it to 448 (bicubic); larger images stay at native resolution.
2. Take three 224×224 centre crops: **raw**; **scale_half** (whole image downscaled 2×, bicubic); **resize224** (short side resized to 224, bicubic).
3. Normalise with ImageNet mean/std and run DINOv3-H+ with the merged LoRA in FP32; take `pooler_output`.
4. L2-normalise each view's feature, average the three, L2-normalise again: `score = w·x + b`.

## Results

Full coverage of 12 public benchmarks (848,940 images), one fixed threshold chosen on the training set and never
adjusted on test data. bACC = balanced accuracy at that threshold. Search visibility: **L0** benchmarks' scores were
shown to the search agent and **L1** entered only an aggregate feedback score, so both are development results;
**L2** never entered the search and is the clean test.

| Level | Benchmark | Images | bACC (%) | AUROC (%) |
|---|---|---:|---:|---:|
| L0 | AIGI-Now | 36,000 | 94.73 | 98.13 |
| L0 | Chameleon | 26,033 | 94.87 | 99.00 |
| L0 | SynthWildX | 1,782 | 94.37 | 99.10 |
| L0 | AIGIBench | 212,802 | 88.21 | 95.81 |
| L1 | GenImage | 100,000 | 97.57 | 99.22 |
| L1 | Synthbuster | 10,000 | 99.72 | 100.00 |
| L1 | AIGCDetectionBenchmark | 152,597 | 96.42 | 99.05 |
| L1 | WildRF | 2,503 | 98.40 | 99.90 |
| L2 | CommunityForensics | 51,636 | 97.09 | 99.41 |
| L2 | DRCT-2M | 57,000 | 99.26 | 99.94 |
| L2 | RealChain | 13,999 | 84.91 | 93.77 |
| L2 | DailyBench-Fake | 184,588 | 86.52 | 94.53 |

Comparison on the same backbone and the same training data (bACC / AUROC, %, macro over benchmarks):

| Detector | All 12 | L0 (search-visible) | L1 (aggregate feedback only) | L2 (search-excluded) |
|---|---|---|---|---|
| Frozen DINOv3-H+ linear probe | 84.25 / 92.01 | 82.17 / 91.74 | 90.79 / 96.08 | 79.79 / 88.22 |
| DINOv3-H+ + standard BCE LoRA | 90.20 / 95.77 | 87.16 / 95.36 | 95.99 / 98.65 | 87.44 / 93.31 |
| Effort (same backbone & data) | 91.72 / 96.27 | 90.29 / 96.07 | 95.72 / 98.28 | 89.13 / 94.46 |
| **ForenEvolve (this model)** | 94.34 / 98.15 | 93.04 / 98.01 | 98.03 / 99.54 | 91.94 / 96.91 |

"Effort (same backbone & data)" is the Effort recipe (ICML'25, SVD residual adaptation) retrained by us on DINOv3-H+
and OpenFake-20K with the same budget; it was the strongest of three published recipes we transplanted (Effort, SAFE,
DDA-style alignment). This model is higher than every row above on each of the 12 benchmarks, in both metrics.

## Training

- **Data**: OpenFake-20K, 10,000 real photographs (JPEG, 14 source shards) and 10,000 generated images from 55
  generators (e.g. FLUX.1-dev, Midjourney 6, DALL·E 3, Stable Diffusion 1.x/XL/Turbo, Qwen-Image, Imagen 4, Seedream 4).
- **Adaptation**: LoRA r=8 / alpha 16 on attention, 2 epochs over 20,000 images, batch 32, lr 1e-4, native-resolution
  224 crops. Loss = BCE + 0.5 × class-conditional patch-geometry term (per-dimension patch-token variance floor 0.5 +
  inter-class cosine) + 0.25 × pairwise margin term on mean patch tokens.
- **Augmentation** (both classes): with probability 0.7, a bilinear downscale to a random factor in [0.6, 1.0] and back.
- **Readout**: L2-regularised logistic regression (C=1) on the fused three-view feature; threshold = the training-set
  score that maximises balanced accuracy.

## Limitations

- **Selection**: this program was the best of a search whose feedback included the L0 benchmarks, and it is the best of
  three independent search runs. The other two runs' best programs score s1: 92.27 / 97.08, s2: 92.57 / 97.15 (12-benchmark bACC / AUROC, %).
  Quote L2 when you need an untouched estimate.
- **Fixed threshold**: on some sets the ranking is better than the decision; DailyBench-Fake has AUROC
  94.5% but bACC 86.5% at the training-set threshold. Recalibrate on your own data if you can.
- **Hard cases**: face swaps (AUROC 0.77–0.86 on AIGIBench's face-swap subsets) and image-to-image edits, where most of the
  image comes from a real photograph.
- **Input handling**: small images are upscaled to a 448-px short side; behaviour on heavily recompressed or social-media
  images beyond JPEG, resizing and blur has not been characterised.

## Verification

`inference.py` was checked against the per-image scores of our reported evaluation on 255 images from
11 benchmarks (CommunityForensics images were not available locally), using the official base checkpoint
from ModelScope: score correlation 1.000000, max |Δscore| 0.0002 (our evaluation stored
features in FP16), decisions identical on 255/255 images.

## License

The adapter and head are derived from Meta's DINOv3 model and require the DINOv3 backbone to run. Use of the backbone,
and of anything derived from it, is subject to the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).

## Citation

Paper forthcoming.

## 中文简介

ForenEvolve 检测器：在官方 DINOv3-ViT-H+/16 上加 LoRA（r=8），用 OpenFake-20K 训练、三视图线性读出，是 ForenEvolve
（基于 LLM agent 的检测器程序搜索）找到的最优程序。本仓库只含 LoRA 适配器与读出头，骨干需另行下载官方权重
（`inference.py` 会自动从 ModelScope 获取）。12 个公开 benchmark 全量评测：bACC 94.34% / AUROC 98.15%；
其中搜索完全未见的 L2 四面为 91.94% / 96.91%。
