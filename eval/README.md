# 评测 setting

## 推理与预处理协议（F 协议，12 benchmark 主表所用）

1. 以 RGB 解码，不做 EXIF 旋转。
2. 短边 < 448 时，双三次上采样到短边 448；其余保持原分辨率。
3. 取三个 224×224 中心裁剪视图：
   - `raw`：原图中心裁剪；
   - `scale_half`：整图双三次下采样 2× 后中心裁剪；
   - `resize224`：短边双三次缩放到 224 后中心裁剪。
4. ImageNet mean/std 归一化，FP32 过 DINOv3-H+ + 合并后的 LoRA，取 `pooler_output`。
5. 每个视图 L2 归一化 → 三视图平均 → 再 L2 归一化 → `score = w·x + b`。
6. 阈值：训练集上拟合并冻结（−0.6158），评测集不调阈值。

指标：AUROC、bACC（固定阈值）、accuracy；部分表另报 recall@FPR=0.1% 与 format-only 对照。
配对 bootstrap 按 collection/group 重采样，不按图片重采样。

## 代表性 benchmark

| Level | Benchmark | n | bACC | AUROC |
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

L0/L1 是开发面，L2 才是搜索完全未见的干净测试面。阈值口径、format-only 对照和污染分级见
`_asset/README.md` 与论文正文；`settings/benchmark_settings.json` 是机读版本。

## 快速复现（只用发布包）

```bash
pip install -r eval/requirements.txt

# 1) 生成 manifest（按数据集实际位置设置环境变量）
AIGI_EVAL_ROOT=/path/to/aigi EVAL_ROOT=/path/to/eval_root \
COCO_REAL=/path/to/coco/val2017 EVAL_OUT=eval_output/manifests \
python eval/scripts/build_eval_manifests.py --only SynthWildX

# 2) 用发布版 adapter + head 直接评测（不依赖内部 run 目录或特征缓存）
python eval/scripts/eval_released.py \
  --manifest-dir eval_output/manifests --benchmark SynthWildX \
  --base /path/to/dinov3-vith16plus-pretrain-lvd1689m \
  --out eval_output/released_eval.csv
```

`eval_released.py` 输出逐 benchmark 的 `n / n_scored / coverage / threshold /
AUROC / bACC / acc` 到 CSV，并在同目录写一个含宏平均的 JSON。它调用
`model/inference.py` 的同一套预处理与打分逻辑；指定 `--benchmark` 可只跑一个集，
`--limit N` 可做小样本冒烟。

## 环境变量与数据目录

| 变量 | 用途 | 默认 |
|---|---|---|
| `AIGI_EVAL_ROOT` | 八个主 benchmark 数据根（`synthwildx/`、`genimage/` 等） | `data/aigi` |
| `EVAL_ROOT` | 额外 benchmark 数据根（`DRCT-2M/`、`RealChain/`、`DailyBench/` 等） | `data` |
| `COCO_REAL` | COCO val2017 原图（DDA-COCO、EvalGEN、DRCT-2M 的负样本） | `data/coco/val2017` |
| `EVAL_MANIFESTS` | manifest 目录 | `eval_output/manifests` |
| `EVAL_FEATS` | 特征缓存目录（`eval_full_*` / 历史流程） | `eval_output/feats` |
| `EVAL_OUT` | 结果输出目录 | `eval_output/results` |
| `DINO_BASE` | DINOv3-H+ 起点（本地目录、ModelScope 或 HF id） | `facebook/dinov3-vith16plus-pretrain-lvd1689m` |
| `RSI_CODE` | `method/` 树位置（`score_coverage_recipe.py` 使用） | 仓库内 `method/` |

`build_eval_manifests.py` 需要的数据集目录（未随包分发）：

- `AIGI_EVAL_ROOT/<name>/...`：`synthwildx/`、`genimage/`、`synthbuster/`、`chameleon/`、`aigibench/`、`aigi_now/`、`community_forensics/`、`openfake/`
- `EVAL_ROOT/<name>/...`：`AIGCDetectionBenchmark/`、`ForenSynths/`、`WildRF/`、`DDA-COCO/`、`EvalGEN/`、`DRCT-2M/`、`RealChain/`、`DailyBench/FakeBench/`
- `COCO_REAL`：COCO val2017 图像目录

## 脚本

- `scripts/eval_released.py`：**发布版独立评测**（manifest + 发布包 adapter/head，输出逐 benchmark 指标）。
- `scripts/build_eval_manifests.py`：按 benchmark 目录约定生成统一 manifest（16 个集，路径由上述环境变量控制）。
- `settings/benchmark_settings.json`：主 checkpoint 的逐 benchmark n / 阈值 / 指标 / 协议。
- `settings/l3_sampling.json`：L3 子集抽样方式（4,000/benchmark，seed 20260915）。
- `settings/trainset_audit.json`：OpenFake-20K 训练池构成。
- `scripts/eval_full_extract.py` / `scripts/eval_full_score.py`：历史全量特征提取与打分（依赖内部 workspace 特征缓存，仅作研究档案）。
- `scripts/extract_multi.py` / `scripts/score_coverage_recipe.py`：同骨干多配方对比的提取与打分（依赖 `--run` 目录布局）。
- `results/`：`per_benchmark.csv`、`sota_matrix.csv`、`recipes_same_backbone.csv`。

数据集本身不随包分发；所有脚本的默认路径均可用环境变量覆盖。
