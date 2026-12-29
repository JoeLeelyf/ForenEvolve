# 核心方法代码

ForenEvolve 的方法核心：用一个 LLM proposer 在固定骨干（DINOv3-ViT-H+/16）上迭代提出**可执行检测器程序**，
由 harness 做预检、确定性检查、标签置换门、配对 bootstrap 与分层晋升。

## 结构图

```mermaid
flowchart TB
    subgraph IN["输入（真实运行需自备；smoke 自动生成合成版）"]
        SPEC["experiment spec<br/>dataset · budget · slots · policy"]
        DATA["训练清单 + 特征缓存<br/>split_train/dev + feats/*.npz"]
        KB["knowledge/（可选）<br/>文献卡 + source_registry.json"]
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

## 快速开始（5 分钟，无需 GPU / LLM / 数据集）

```bash
pip install -e method              # 可编辑安装；提供 `forenevolve` 命令
forenevolve check                  # 依赖、模块导入、真实运行所需输入的检查报告
forenevolve smoke                  # CPU 端到端闭环，约 2–3 分钟
forenevolve smoke --resume-test    # 额外测试：运行中 kill 控制器后恢复
```

未安装时也可直接 `python method/forenevolve.py smoke`。

`smoke` 跑的是**真实控制器**（`research_harness.run`），两轮 × 4 个槽（T0/T1/T2/T2），完整经过
`prepare_workspace → 提案 → 交付预检 → worker 打分（T0 缓存特征 / T1 train_image_op / T2 LoRA）
→ 确定性重拟合 · 标签置换 · batch 不变性 → 与 reference 的配对门 → 归档 + frontier`。
只替换三样东西：

| 替换 | smoke 中 | 真实运行 |
|---|---|---|
| 骨干 | 8 维随机 CPU 小网络（带 q/v 投影供 LoRA） | DINOv3-ViT-H+/16 |
| proposer | 脚本化：每个 tier 写一个固定的 `LinearProbe` 子类；受控会话只改 `fit` | Qwen / OpenAI 兼容端点 |
| 数据 | 生成的随机 PNG + 合成标签 | OpenFake-20K + L3 留出集 |

通过只说明编排、门、预算与记账在你的机器上能工作；**它产生的数字没有任何科学意义**。
输出写在 `--root`（默认 `/tmp/forenevolve_smoke`），`logs/smoke_report.json` 是检查结果。

## 文件

| 路径 | 作用 |
|---|---|
| `forenevolve.py` | 命令行入口：`check` / `smoke` / `prepare` / `run` |
| `pyproject.toml` | 可编辑安装与依赖（`pip install -e method`；可选 `[vae]` `[dev]`） |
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
| `programs/baseline_linear_probe.py` | 冻结特征 + 逻辑回归，所有候选的配对对照 |
| `programs/baseline_main_reference.py` | 搜索开始时打分的 reference（raw + scale_half 支持集） |
| `programs/cand_i3035_s1_0.py` | 主实验最终胜出的检测器程序（与 `model/training_program/` 同一文件） |
| `scripts/score_one.py` | 单候选 worker 进程（控制器按 GPU 派发） |
| `scripts/smoke.py` | 合成 CPU 端到端测试 |
| `knowledge/` | 3 条示例文献卡（展示 schema）+ 空 `source_registry.json`；真实知识库需自建 |
| `research_harness.py` | 多槽研究流控制器（v3 主实验入口） |
| `meta_harness.py` | 早期单流 search 入口与归档/预算工具 |
| `configs/spec.example.json` | 主实验同构的 spec 模板（6 槽 T2/T2/T2/T1/T1/T0，路径与端点需替换） |
| `configs/spec.t0_minimal.json` | 最小真实 spec：2 个 T0 槽 × 5 轮、3 个视图，不训练 LoRA、不改训练像素 |
| `configs/evaluator.example.json` | evaluator 配置模板（`xdev_dir` / `robustness_manifest`） |
| `requirements.remote.txt` | 源运行环境版本快照 |

## 真实运行需要的输入

`forenevolve check` 会逐项报告。`smoke` 不需要以下任何一项。

| 输入 | 用途 | 形态 |
|---|---|---|
| spec JSON | 运行配置 | 从 `configs/` 的模板改；路径必须是绝对路径 |
| `split_train.parquet` / `split_dev.parquet` | 训练/开发划分（spec 的 `manifest_dir`） | 列含 `leaf, shard, idx, label, generator, fmt, width, height, sha256`；train 类别均衡；train/dev 在行、组、内容哈希上都不相交 |
| `split_{train,dev}__<backbone>[__<view>].npz` | T0/T1 用的缓存特征（spec 的 `features_dir`） | 键 `F, y, ok, leaf, generator, fmt, width, height`，与 manifest 逐行对齐 |
| `DINOV3_HUGE` | DINOv3-H+ 骨干权重目录 | `prepare` 会对权重文件取指纹 |
| `MDS_AIGI_ROOT` | 原始训练/开发图像 | 所有 tier 都需要：评测侧对每个候选都经同一骨干重提取 dev 与留出集（`common_eval`），T1/T2 还要重提取训练集 |
| evaluator JSON | 留出集特征目录 `xdev_dir`（`xdev_L3-<name>__<backbone>.npz` + `L3_manifest.parquet`）与可选鲁棒性 manifest | 见 `configs/evaluator.example.json`；放在 workspace 之外，proposer 读不到 |
| proposer 端点 | OpenAI 兼容服务（vLLM 等） | spec 的 `proposers[]`，key 从 `api_key_env` 指定的环境变量读取 |
| `knowledge/literature/*.md`（可选） | 提案检索的文献卡 | front matter 字段见示例卡；`policy.literature=false` 时可为空 |
| `bubblewrap`（可选） | proposer 的 `run_python` 沙箱 | 缺失时该工具拒绝执行，其余流程不受影响 |

### 准备并启动

```bash
export DINOV3_HUGE=/path/to/dinov3-vith16plus-pretrain-lvd1689m
export MDS_AIGI_ROOT=/path/to/mds/aigi
export PROPOSER_API_KEY=...

# 1) 冻结本次实验身份并生成运行 workspace（目标目录必须为空）
forenevolve prepare method/configs/spec.t0_minimal.json \
    --destination /path/to/run_workspace \
    --evaluator-config method/configs/evaluator.example.json

# 2) 在 workspace 内启动控制器（使用 workspace 中冻结的代码副本）
forenevolve run --workspace /path/to/run_workspace --gpus 0,1
```

运行产物（`logs/`、`programs/cand_*.py`、SQLite 账本、会话轨迹）全部写在 workspace 内，
不会回写本仓库；`.gitignore` 也排除了这些路径。本仓库**不包含**我们自己运行的日志、轨迹、
候选归档或观察记录，只包含代码、模板、示例知识卡与主实验最终胜出的程序。
