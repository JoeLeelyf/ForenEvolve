
<h1 align="center">
  <font color=#1c6b62>ForenEvolve</font>: Hypothesis-Driven Program Evolution for AI-Generated Image Detection
</h1>

<p align="center">
  <a href="docs/assets/preprint.pdf" style="margin-right: 10px;">
    <img src="https://img.shields.io/badge/ICLR-2027-1c6b62.svg">
  </a>
  <a href="https://huggingface.co/JoeLeelyf/ForenEvolve" style="margin-right: 10px;">
    <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-ForenEvolve-ffd21e">
  </a>
  <a href="https://modelscope.cn/models/joeleelyf/ForenEvolve" style="margin-right: 10px;">
    <img src="https://img.shields.io/badge/ModelScope-ForenEvolve-624aff">
  </a>
  <a href="https://joeleelyf.github.io/ForenEvolve/" style="margin-right: 10px;">
    <img src="https://img.shields.io/badge/Project-ForenEvolve-black?logo=github">
  </a>
</p>

<p align="center">
  Yifei Li<sup>1</sup>, Jihang Wu<sup>1</sup>, Yanran Zhang<sup>1</sup>, Yu Zheng<sup>1,2</sup>, Lei Chen<sup>1</sup>, Jie Zhou<sup>1</sup>, Jiwen Lu<sup>1&dagger;</sup><br>
  <sup>1</sup>Department of Automation, Tsinghua University<br>
  <sup>2</sup>Beijing Tsinghua Institute for Frontier Interdisciplinary Innovation<br>
  <sup>&dagger;</sup>Corresponding author<br>
  <b>Accepted at ICLR 2027</b>
</p>

> **Abstract:** Developing an AI-generated image detector involves coupled choices: which forensic cues to extract, how to preserve them under image processing, and how to adapt pretrained features without overfitting to known generators. Because these choices interact, a revision's value becomes clear only after testing across image sources and processing conditions, so automation requires feedback that shows where a revision helps or fails and a record that carries this evidence forward. We introduce **ForenEvolve**, an agentic framework for hypothesis-driven evolution of detector programs. Its search space spans three nested capability tiers: frozen forensic feature views and readouts, training-image transformations, and low-rank backbone adaptation with programmable losses. Before each experiment, a language-model agent records a hypothesis and predicted outcome; the revision is then measured across image sources and processed copies of the same images, with controlled revisions compared against their parents. Persistent experimental lineages link each outcome to its prediction, so later revisions build on accumulated evidence. The discovered detector reaches 94.34% mean balanced accuracy across 12 public benchmarks, exceeding the strongest published detector by 9.12 percentage points; it ranks first on nine, including all four excluded from search, where it reduces mean balanced error by 55% relative to the best published result. With the same backbone and training data, it exceeds standard adaptation by 4.14 points overall and outperforms three transplanted state-of-the-art recipes on every benchmark.

## 💡 Key Insights

### 1. Detector design is a stack of programmable layers
Forensic cues, augmentation, adaptation and readout are not separate tricks. Each is a layer that one detector program declares, and every layer can be edited and tested on its own:

| | Layer | What it decides | Examples | Tier |
|:-:|---|---|---|:-:|
| ① | **Forensic views** | which signal reaches the backbone | raw · half-scale · resize224 · high-pass · residual · log-DCT | T0 |
| ② | **Training data** | what traces the model learns from | `train_image_op`: JPEG, resampling, blur; synthesis plans | T1 |
| ③ | **Backbone adaptation** | how the representation changes | LoRA config + `adapt_loss`: BCE, patch geometry, margins | T2 |
| ④ | **Readout** | how features become one score | view fusion · linear / MLP head · score transform · threshold | T0 |

The layers are nested by cost, so cheap experiments keep running while costly ones train, and higher layers reuse components found below them. **The layers only pay off together:** with 30 proposals, opening training-image edits on top of frozen views barely moves the objective (ΔJ 0.0199 → 0.0202), but once the backbone can adapt, the same edits shape what it learns (ΔJ **0.0696**, 3.4×).

### 2. A pre-registered agent finds designs that human recipes miss
Before each experiment the agent writes down what it expects: **Predict** (research card) → **Control** (change one component against a measured parent) → **Measure** (per image source and per processed copy) → **Carry forward** (the lineage keeps the question open while it improves). Comparing prediction with outcome tells the agent where to search next.

- **It matters where search never looked.** Under the same 240-experiment budget, removing the hypothesis protocol costs **3.86 points** on the four search-excluded benchmarks; OpenEvolve and ShinkaEvolve fall short by a similar margin.
- **It is not a known recipe retuned.** The final detector combines a resampling schedule from one experimental lineage with a patch-variance-floor loss measured in another, and beats the human-designed recipes of Effort, SAFE and DDA, rebuilt on the same backbone and data, on every benchmark.
- **It transfers.** Reused *without any search*, the discovered recipe lifts other backbones over standard BCE training: DINOv3-L 85.36 → **89.70**, DINOv2-L 80.34 → **84.17**, CLIP-L 77.24 → **82.92** (overall bACC).

## 🌟 Introduction

### 🎯 Core Capabilities
Instead of scoring candidate programs by a single number, ForenEvolve treats every experiment as a **registered test of a stated prediction**:
- **Hypothesis-Driven Revision**: Before training, the agent writes a *research card* with the question, the edited component, the predicted outcome and a falsification criterion.
- **Condition-Level Feedback**: Each revision is measured across image sources and across processed copies (compression, resizing and their compositions) of the same images, so tradeoffs hidden by the aggregate objective become visible.
- **Experimental Lineages**: Outcomes are archived with their program and prediction; a research question stays open across revisions, and later edits can retrieve and combine measured components from other streams.
- **LLM-Free Inference**: The selected detector runs with fixed parameters and no language model at inference.

<p align="center">
  <img src="docs/assets/teaser.png" alt="ForenEvolve overview" width="95%">
</p>

### 🧩 Nested Capability Tiers
The search space is organised by cost, so inexpensive experiments continue alongside costly ones and higher tiers can reuse components found by lower tiers:

| Tier | What the program may change | Median cost per candidate |
|---|---|---|
| **T0** | Frozen-feature views, their combination, the readout and its training loss | ~14 s |
| **T1** | + training-image operations (`train_image_op`) applied before the backbone sees the pixels | ~2,000 s |
| **T2** | + LoRA adaptation of the backbone with a programmable loss (`adapt_loss`) | ~1,600 s |

Only the training side changes; views, evaluation rows and thresholds stay fixed, so T0/T1/T2 candidates are compared on the same terms.

## 🚀 Methodology

Each round of ForenEvolve runs a **registered test**:

1. **Propose**: The language-model agent reads context from the archive — the stream's open question, its preceding experiment, recent results and the strongest programs across streams — and writes a research card together with an executable detector program.
2. **Control**: In a controlled revision, the candidate differs from its measured parent in exactly one component; a source check enforces this before execution. Open exploration may combine components from several measured programs.
3. **Measure**: The program is trained and scored, producing a condition vector over development sources and processing conditions; the search objective $J$ averages source scores with the mean processing score.
4. **Archive**: The observation is stored with the program, its parent and its prediction, so the next card can test, refine or abandon the hypothesis.

<p align="center">
  <img src="docs/assets/method.png" alt="ForenEvolve method" width="95%">
</p>

## 📈 Experimental Results

Pooled balanced accuracy (bACC, %) at a single threshold selected on training data. **L0** benchmarks give anonymous per-benchmark feedback, **L1** enter only an aggregate score, and **L2** are excluded from search.

| Method | L0 | L1 | L2 | All 12 |
|---|---:|---:|---:|---:|
| *Published detectors* | | | | |
| DDA | 81.65 | 89.98 | 82.08 | 84.57 |
| GAPL | 80.65 | 92.30 | 80.75 | 84.57 |
| BCNet | 82.98 | 96.60 | 76.09 | 85.22 |
| OmniVL-Guard-2B | 81.43 | 86.61 | 73.32 | 80.45 |
| FakeVLM | 77.52 | 80.47 | 77.88 | 78.62 |
| *Same backbone and training data (DINOv3-H+, OpenFake-20K)* | | | | |
| Frozen-feature reference | 82.17 | 90.79 | 79.79 | 84.25 |
| Standard BCE adaptation | 87.16 | 95.99 | 87.44 | 90.20 |
| SAFE† | 86.92 | 95.00 | 88.08 | 90.00 |
| Effort† | 90.29 | 95.73 | 89.13 | 91.72 |
| DDA-style data† | 84.02 | 93.32 | 86.92 | 88.09 |
| **ForenEvolve** | **93.05** | **98.03** | **91.95** | **94.34** |

† Core recipe transplanted onto the same backbone and training data. Per-benchmark results for all 12 benchmarks (848,940 images) are in [`model/README.md`](model/README.md) and [`eval/results/`](eval/results/).

**Search-excluded benchmarks (L2)**: ForenEvolve ranks first on all four, reducing mean balanced error by 55% relative to the best published result.

<p align="center">
  <img src="docs/assets/evidence.png" alt="Experimental evidence in program revision" width="95%">
</p>

The lineage above shows how the final detector was reached: JPEG trials raised processing robustness (`d5`) but lowered $J$; at round 35 the agent retrieved the round-28 program and added a patch-variance floor measured in another stream.

## 🛠️ Usage

### Repository Structure

| Path | Contents |
|---|---|
| `method/` | Search harness and language-model proposer: detector-program interface, T0/T1/T2 execution, research cards and lineage archive, promotion gates, and the discovered program |
| `model/` | Detector weights and inference: rank-8 LoRA adapter on DINOv3-ViT-H+/16, linear readout (`head.json`), `inference.py`, checksums |
| `eval/` | Evaluation protocol: manifest builder, released-model evaluator, benchmark settings and result tables |
| `docs/` | Project page source (served by GitHub Pages) |

### Requirements
- **Inference**: `pip install -r model/requirements.txt` (PyTorch ≥ 2.1, `transformers` ≥ 4.56, `peft` ≥ 0.17, `modelscope`).
- **Evaluation**: `pip install -r eval/requirements.txt`.
- **Search**: versions of the original runtime are listed in `method/requirements.remote.txt`; proposals use an OpenAI-compatible endpoint (e.g. a locally served Qwen model).
- **Backbone**: the official [DINOv3-ViT-H+/16](https://modelscope.cn/models/facebook/dinov3-vith16plus-pretrain-lvd1689m) checkpoint, downloaded automatically from ModelScope or passed as a local directory.

### Model Weights
The released adapter and readout are on [Hugging Face](https://huggingface.co/JoeLeelyf/ForenEvolve) and [ModelScope](https://modelscope.cn/models/joeleelyf/ForenEvolve). Both hosts serve the same files as `model/` (checked against `SHA256SUMS`):

```bash
# Hugging Face
huggingface-cli download JoeLeelyf/ForenEvolve --local-dir ForenEvolve

# ModelScope
modelscope download --model joeleelyf/ForenEvolve --local_dir ForenEvolve
```

### Inference

```bash
# The DINOv3 backbone is fetched from ModelScope
python model/inference.py photo1.jpg generated.png

# Or use a local copy of the backbone
python model/inference.py --base /path/to/dinov3-vith16plus-pretrain-lvd1689m img.jpg
```

Each image prints one JSON line with `image`, `score`, `threshold` (−0.6158) and `fake`. `score` is a linear decision value (higher = more likely AI-generated), not a calibrated probability; `fake = score >= threshold`.

### Data Preparation
Benchmark images are not redistributed. Place them under the roots below (all paths can be overridden by environment variables; see [`eval/README.md`](eval/README.md)):

| Variable | Contents | Default |
|---|---|---|
| `AIGI_EVAL_ROOT` | `synthwildx/`, `genimage/`, `synthbuster/`, `chameleon/`, `aigibench/`, `aigi_now/`, `community_forensics/` | `data/aigi` |
| `EVAL_ROOT` | `AIGCDetectionBenchmark/`, `WildRF/`, `DRCT-2M/`, `RealChain/`, `DailyBench/FakeBench/` | `data` |
| `COCO_REAL` | COCO val2017 real images | `data/coco/val2017` |

### Evaluation

- build manifests: generate a unified manifest for each benchmark.
```bash
AIGI_EVAL_ROOT=/path/to/aigi EVAL_ROOT=/path/to/eval_root \
COCO_REAL=/path/to/coco/val2017 EVAL_OUT=eval_output/manifests \
python eval/scripts/build_eval_manifests.py --only SynthWildX
```

- evaluate: score the released adapter and head with the fixed training-set threshold.
```bash
python eval/scripts/eval_released.py \
    --manifest-dir eval_output/manifests \
    --benchmark SynthWildX \
    --base /path/to/dinov3-vith16plus-pretrain-lvd1689m \
    --out eval_output/released_eval.csv
```

The evaluator writes per-benchmark `n / coverage / threshold / AUROC / bACC / accuracy` to CSV and a macro-averaged JSON next to it. It uses the same preprocessing and scoring path as `model/inference.py`; omit `--benchmark` to run all manifests, or add `--limit N` for a quick smoke test.

### Retraining the Released Detector

`method/scripts/retrain_release.py` trains the selected program (`cand_i3035_s1_0`) the way the search trained it — rank-8 LoRA on DINOv3-H+ with the program's own image operation and loss, then the three-view logistic readout and the training-set threshold — and writes an adapter and `head.json` in the format of `model/`, so `model/inference.py --adapter … --head …` and `eval/scripts/eval_released.py` use it directly. One adaptation over 20,000 images takes roughly 15–30 minutes on one A100.

The training data is OpenFake-20K: 20,000 training and 4,686 dev images from [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake). `method/data/openfake20k/` lists them by SHA-256 (no images), and `method/scripts/fetch_openfake20k.py` rebuilds them from a local copy of the public parquet files:

```bash
export DINOV3_HUGE=/path/to/dinov3-vith16plus-pretrain-lvd1689m
python method/scripts/fetch_openfake20k.py --hf-dir /data/openfake_hf --out /data/openfake20k
python method/scripts/retrain_release.py --data /data/openfake20k --out runs/retrain --gpu 0
# Refit only the readout on the released adapter (minutes): checks your data against ours
python method/scripts/retrain_release.py --data /data/openfake20k --out runs/refit --adapter model/adapter
```

`runs/*/report.json` compares the result with the released files and with the reference dev metrics (AUROC 0.9965, bACC 0.9701, threshold −0.6158). Two limits apply. We built OpenFake-20K before OpenFake's v2 repair, which removed the nano-banana generator; 101 training images are therefore no longer public, and a rebuild needs `--allow-partial` on both scripts. And adaptation runs in bf16 on GPU kernels, so a retrained adapter is close to, not bit-identical with, the released one. The content-hash rebuild from the public files has not been run end to end by us; both scripts were tested on a small set of real images and on synthetic fixtures. The search that selected this program is not reproduced here — `method/` provides the harness and settings to run a new search.

### Program Search

Install the search harness (editable: `prepare` copies and fingerprints the source tree into each run workspace):

```bash
pip install -e method
forenevolve check     # dependencies, module imports, and which real-run inputs are missing
forenevolve smoke     # CPU end-to-end run on a synthetic fixture, ~3 min
```

`smoke` needs no GPU, LLM endpoint, weights or dataset. It runs the real controller for two rounds over T0/T1/T2 slots — proposal, delivery preflight, worker scoring, deterministic refit, label-permutation and batch-invariance gates, the paired gate against the reference, and the archive/frontier — with only the backbone (a tiny CPU module), the proposer (scripted programs) and the data (random images) replaced. A pass shows the orchestration works on your machine; its numbers have no scientific meaning. Add `--resume-test` to also kill and resume the controller mid-run.

Unit tests cover the research ledger and scheduler, delivery and recovery, tier contracts, the source registry and the proposer sandbox. They use fixtures only and run on CPU; the sandbox tests need [bubblewrap](https://github.com/containers/bubblewrap).

```bash
pip install -e "method[dev]"
cd method && python -m pytest tests -q
```

A real search freezes an experiment identity, then runs concurrent proposal streams against a shared archive:

```bash
export DINOV3_HUGE=/path/to/dinov3-vith16plus-pretrain-lvd1689m
export MDS_AIGI_ROOT=/path/to/training/images
export PROPOSER_API_KEY=...

# 1) Freeze code / data / weights / knowledge fingerprints into a new run workspace
forenevolve prepare method/configs/spec.t0_minimal.json \
    --destination /path/to/run_workspace \
    --evaluator-config method/configs/evaluator.example.json

# 2) Launch the controller from the workspace's frozen copy of the code
forenevolve run --workspace /path/to/run_workspace --gpus 0,1
```

`configs/spec.t0_minimal.json` is the smallest real configuration (two T0 slots); `configs/spec.example.json` mirrors the main experiment (T2/T2/T2/T1/T1/T0). A real run needs train/dev manifests, feature caches, a held-out selection surface, the backbone and a proposer endpoint. `method/scripts/` builds the first three from your own image folders (`build_folder_dataset.py`, `extract_features.py`, `build_heldout.py`); the walkthrough, tested end to end on 168 real images with a local Qwen3.8-27B proposer, is in [`method/README.md`](method/README.md). The literature base is optional — three example cards in `method/knowledge/` show the schema. This repository contains no logs, trajectories or candidate archives from our own runs.

## ⚖️ License

The code in this repository is released under the [Apache License 2.0](LICENSE). The adapter and readout are derived from Meta's DINOv3 and require the DINOv3 backbone to run. Use of the backbone, and of anything derived from it, is subject to the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/). Users must also adhere to the licenses and access terms of the training data (OpenFake) and of each evaluation benchmark.

## 📍 Citation

If you find ForenEvolve useful, please cite our paper:

```bibtex
@inproceedings{li2027forenevolve,
  title={ForenEvolve: Hypothesis-Driven Program Evolution for AI-Generated Image Detection},
  author={Li, Yifei and Wu, Jihang and Zhang, Yanran and Zheng, Yu and Chen, Lei and Zhou, Jie and Lu, Jiwen},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```
