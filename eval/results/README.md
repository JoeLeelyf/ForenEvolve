# 评测结果表

- `per_benchmark.csv` — 全量 100% 覆盖评测，逐 benchmark 一行（含 arm、candidate、views、threshold、n、coverage、AUROC、bACC、acc）。
- `sota_matrix.csv` — 主 checkpoint 与基线/消融在 12 个 benchmark + 3 个附加集上的矩阵，`status` 为 `measured` 或 `pending`。
- `recipes_same_backbone.csv` — 同骨干同数据下重训的已发表配方（Frozen DINOv3-H / Standard BCE / SAFE / Effort / DDA-style）。
