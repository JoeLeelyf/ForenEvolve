# ForenEvolve

[ICLR2027] ForenEvolve: Hypothesis-Driven Program Evolution for AI-Generated Image Detection

开源暂存包说明：

本目录把论文/项目需要公开的三类资产整理在一起，**尚未发布**，用于发布前审查与裁剪。

| 目录 | 内容 | 来源 |
|---|---|---|
| `method/` | 核心方法代码：LLM-agent 检测器程序搜索框架（harness + proposer + 主实验胜出程序） | `harness/`, `proposer/`, `meta_harness.py`, `research_harness.py`, `programs/` |
| `model/` | 主实验权重与推理代码：LoRA adapter、读出头、`inference.py`、模型卡、校验和 | `scripts/release_modelscope/pkg`（已发布到 ModelScope `joeleelyf/ForenEvolve`） |
| `eval/` | 代表性 benchmark 上的评测 setting、评测脚本与结果表 | `_asset/settings/`, `_asset/fullset/`, `scripts/eval_*.py`, `scripts/recipes/` |

## 快速开始（推理）

见 `model/README.md`：

```bash
pip install -r model/requirements.txt
python model/inference.py photo1.jpg generated.png
```

## 评测复现

```bash
pip install -r eval/requirements.txt
python eval/scripts/build_eval_manifests.py --only SynthWildX
python eval/scripts/eval_released.py --manifest-dir eval_output/manifests --benchmark SynthWildX \
    --base /path/to/dinov3-vith16plus-pretrain-lvd1689m --out eval_output/released_eval.csv
```

该脚本只依赖发布包 `model/` 与 benchmark manifest，不依赖内部运行目录或特征缓存。
完整协议与环境变量见 `eval/README.md`。

## 主实验结果速览

12 个公开 benchmark 全量评测（848,940 张），固定训练阈值 −0.6158：

| Level | 含义 | 代表 benchmark |
|---|---|---|
| L0 | 搜索可见（开发面） | AIGI-Now, Chameleon, SynthWildX, AIGIBench |
| L1 | 仅聚合反馈进入搜索 | GenImage, Synthbuster, AIGCDetectionBenchmark, WildRF |
| L2 | 搜索从未接触（干净测试面） | CommunityForensics, DRCT-2M, RealChain, DailyBench-Fake |

完整逐 benchmark 数字和协议见 `eval/`，不要脱离 `eval/README.md` 的口径单独引用。

## 发布前仍需处理

见 `RELEASE_CHECKLIST.md`。
