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

## 脚本

- `settings/benchmark_settings.json`：主 checkpoint 的逐 benchmark n / 阈值 / 指标 / 协议。
- `settings/l3_sampling.json`：L3 子集抽样方式（4,000/benchmark，seed 20260915）。
- `settings/trainset_audit.json`：OpenFake-20K 训练池构成。
- `scripts/build_eval_manifests.py`：按 benchmark 目录约定生成统一 manifest（路径经 `AIGI_EVAL_ROOT` 等环境变量配置）。
- `scripts/eval_full_extract.py` / `scripts/eval_full_score.py`：全量特征提取与打分。
- `scripts/extract_multi.py` / `scripts/score_coverage_recipe.py`：同骨干多配方对比的提取与打分。
- `results/`：`per_benchmark.csv`、`sota_matrix.csv`、`recipes_same_backbone.csv`。

数据集本身不随包分发；脚本中的路径默认值已改为相对路径，需按实际数据位置设置环境变量。
