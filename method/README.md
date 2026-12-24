# 核心方法代码

ForenEvolve 的方法核心：用一个 LLM proposer 在固定骨干（DINOv3-ViT-H+/16）上迭代提出**可执行检测器程序**，
由 harness 做预检、确定性检查、标签置换门、配对 bootstrap 与分层晋升。

## 文件

| 路径 | 作用 |
|---|---|
| `harness/` | 冻结特征/多视图提取、T0/T1/T2 三层执行、网关、预算、知识库、T2 LoRA 适配、评估与晋升门 |
| `proposer/` | Qwen 提案会话、工具沙箱、`SKILL.md` 任务说明与工具协议 |
| `programs/detector_program.py` | 检测器程序的基类与接口（`fit` / `score` / `train_image_op` / `adapt_loss`） |
| `programs/cand_i3035_s1_0.py` | 主实验最终胜出的检测器程序（与 `model/training_program/` 同一文件） |
| `research_harness.py` | 多槽研究流控制器（v2.3 主实验入口） |
| `meta_harness.py` | 早期单流 search 入口与归档/预算工具 |
| `requirements.remote.txt` | 源运行环境版本快照 |

## 运行前配置

代码不包含训练数据、特征缓存、知识库正文和私有评测集。复制后需要按 `README` 的说明准备：
- `MDS_AIGI_ROOT` / `SD21_VAE`（数据与 VAE，见 `harness/features.py`）
- `RSI_SOURCE_BASE`（允许读取的第三方实现目录）
- `RSI_SEALED_ROOT` / `RSI_L3_MANIFEST`（隔离评测位置）
- 提案模型端点与 API key（`RSI_PROPOSER_ENDPOINTS` 等，示例见 `ops/research_v2.json`）

所有默认值已改为仓库内相对路径，避免携带原机器的私有绝对路径。
