# 核心方法代码

ForenEvolve 的方法核心：用一个 LLM proposer 在固定骨干（DINOv3-ViT-H+/16）上迭代提出**可执行检测器程序**，
由 harness 做预检、确定性检查、标签置换门、配对 bootstrap 与分层晋升。

## 结构图

```mermaid
flowchart TB
    subgraph IN["输入（需自备）"]
        SPEC["experiment spec<br/>dataset · budget · slots · policy"]
        DATA["训练清单 + 特征缓存<br/>split_train/dev + feats/*.npz"]
        KB["knowledge/<br/>文献卡 + source_registry.json"]
        EVAL["evaluator 配置<br/>L3 留出集 + robustness manifest"]
    end

    subgraph CTRL["控制器 · research_harness.py"]
        PREP["--prepare<br/>冻结 release / 数据 / 权重 / 知识指纹"]
        LOOP["run(): 多槽并行循环<br/>预算账本 · 队列 · 按序晋升"]
    end

    subgraph PROP["提案 · proposer/"]
        QWEN["Qwen / OpenAI 兼容端点"]
        TOOLS["工具<br/>read_file · search_knowledge<br/>run_python · read_source · record_research"]
        DELIVER["交付 DetectorProgram<br/>（一个 Python 文件）"]
    end

    subgraph SCORE["评分与门 · harness/"]
        PRE["preflight<br/>fit · 确定性 · batch 不变性"]
        TIER["Tier ladder<br/>T0 冻结特征 + 读出头<br/>T1 + train_image_op<br/>T2 + LoRA adapt_loss"]
        GATE["晋升门<br/>标签置换 · 确定性重拟合<br/>配对 group bootstrap"]
        STORE["ResearchStore / frontier<br/>SQLite · evolution_summary.jsonl"]
    end

    SPEC --> PREP
    DATA --> PREP
    KB --> PREP
    PREP --> LOOP
    LOOP --> QWEN --> TOOLS --> DELIVER --> PRE
    PRE --> TIER --> GATE --> STORE
    STORE --> LOOP
    EVAL --> GATE
    STORE -. "记忆 / 父代证据" .-> QWEN
```

**三个层级（tier ladder）**

```
T0  冻结骨干的缓存特征 + 读出头（loss / margin / 校准 / 多视图组合）     中位 14 s
T1  + train_image_op(im, rng)：在骨干看到图像前重写训练像素             中位 ~2,000 s
T2  + LoRA 适配骨干 + adapt_loss(batch, head)                           中位 ~1,600 s
```

关键契约：**只有训练侧改变，评测侧不动**。因此 T0/T1/T2 候选在同一批评测行上打分，
可以放进同一张归档表比较。每个候选在评分前必须通过确定性重拟合与标签置换门。

## 文件

| 路径 | 作用 |
|---|---|
| `harness/` | 冻结特征/多视图提取、T0/T1/T2 三层执行、网关、预算、知识库、T2 LoRA 适配、评估与晋升门 |
| `harness/experiment.py` | 校验 experiment spec、构造并冻结 workspace 身份（代码/数据/权重/知识指纹） |
| `harness/inner_loop.py` | 单个候选的 fit/score、特征 bundle 加载、确定性检查 |
| `harness/evaluate.py` | 指标（AUROC / bACC / joint）、阈值拟合、配对 bootstrap |
| `harness/gates.py` | 标签置换、确定性、batch 不变性等门 |
| `harness/features.py` | 视图定义（raw / scale_half / resize224 / highpass / npr / vae_rec 等）与骨干加载 |
| `harness/t1.py`, `harness/t2.py` | T1 图像操作、T2 LoRA 适配与自定义 `adapt_loss` |
| `harness/research.py` | 研究课题、研究卡、证据与预算账本（SQLite） |
| `harness/knowledge.py` | 文献/观察知识库与检索记账 |
| `proposer/` | Qwen 提案会话、工具沙箱、`SKILL.md` 任务说明与工具协议 |
| `programs/detector_program.py` | 检测器程序的基类与接口（`fit` / `score` / `train_image_op` / `adapt_loss`） |
| `programs/cand_i3035_s1_0.py` | 主实验最终胜出的检测器程序（与 `model/training_program/` 同一文件） |
| `research_harness.py` | 多槽研究流控制器（v3 主实验入口） |
| `meta_harness.py` | 早期单流 search 入口与归档/预算工具 |
| `configs/spec.example.json` | 脱敏的 experiment spec 模板（路径与端点需替换） |
| `configs/evaluator.example.json` | evaluator 配置模板（`xdev_dir` / `robustness_manifest`） |
| `requirements.remote.txt` | 源运行环境版本快照 |

## 能直接跑吗？

**单模型推理与评测可以**（见 `../model/` 与 `../eval/`）；**完整的搜索流程目前不能只靠本仓库直接跑**。
所有 Python 模块都能正常导入（15 个核心模块已验证），但 `research_harness.py --prepare` 还需要以下输入，
它们未随代码分发：

| 缺失项 | 用途 | 需要的形态 |
|---|---|---|
| `knowledge/literature/*.md` + `knowledge/source_registry.json` | 提案检索的知识库与源码登记 | 文献卡 Markdown（含 front matter）；`prepare_workspace` 会强制读取 |
| `scripts/` | `prepare_workspace` 会整目录复制进运行 workspace | 至少保留该目录（源仓库的辅助脚本） |
| `programs/baseline_linear_probe.py`、`programs/baseline_main_reference.py` | 参考基线与 frozen reference | 实现 `DetectorProgram` 并暴露 `PROGRAM` |
| `data/manifests/split_train.parquet`、`split_dev.parquet` | 训练/开发划分 | 列含 `leaf, shard, idx, label, generator, fmt, width, height`，由 spec 的 `manifest_dir` 指向 |
| `data/feats/*.npz` 特征缓存 | T0/T1 的缓存特征 | 由 `features_dir` 指向，可按视图重建 |
| `MDS_AIGI_ROOT` 下的原始训练图像 | T1 图像操作与 T2 重提取 | MDS 分片或等价 manifest 指向的图像 |
| `DINOV3_HUGE` | DINOv3-H+ 骨干权重目录 | 环境变量指向本地 checkpoint |
| evaluator 配置 JSON | L3 留出集与鲁棒性 manifest | 见 `configs/evaluator.example.json` |
| spec JSON | 运行配置 | 见 `configs/spec.example.json` |
| `env.sh`（可选） | 运行环境变量 | `prepare_workspace` 存在时才会复制 |

### 准备并启动（提供全部输入后）

```bash
export DINOV3_HUGE=/path/to/dinov3-vith16plus-pretrain-lvd1689m
export MDS_AIGI_ROOT=/path/to/mds/aigi
export SD21_VAE=/path/to/vae_sd21
export PROPOSER_API_KEY=...
# 其余数据集/知识库路径按上表准备

# 1) 冻结本次实验身份并生成运行 workspace
PYTHONPATH=method python method/research_harness.py \
  --prepare method/configs/spec.example.json \
  --destination /path/to/run_workspace \
  --evaluator-config method/configs/evaluator.example.json

# 2) 在 workspace 内启动（控制器使用 GPU 0-5 做评分，提案走配置的端点）
cd /path/to/run_workspace
PYTHONPATH=. python research_harness.py --gpus 0,1,2,3,4,5
```

`configs/spec.example.json` 已通过 `harness.experiment.validate` 校验；其中的路径与端点均为占位符，
需要替换为实际位置。所有默认值已改为仓库内相对路径，避免携带原机器的私有绝对路径。
