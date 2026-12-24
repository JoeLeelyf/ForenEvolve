# ForenEvolve

**Hypothesis-Driven Program Evolution for AI-Generated Image Detection**

**Accepted at ICLR 2027**

[Project Page](https://joeleelyf.github.io/ForenEvolve/) · [Paper](docs/assets/preprint.pdf) · [Model weights](https://modelscope.cn/models/joeleelyf/ForenEvolve) · [Evaluation protocol](eval/)

Yifei Li, Jihang Wu, Yanran Zhang, Yu Zheng, Lei Chen, Jie Zhou, Jiwen Lu
Department of Automation, Tsinghua University

ForenEvolve is an agentic framework that evolves AI-generated image (AIGI) detector programs through registered, hypothesis-driven experiments. A language-model agent proposes a revision and, before training, records the hypothesis and predicted outcome in a research card. The revision is then measured across image sources and processed copies of the same images, compared against a controlled parent, and archived in a persistent experimental lineage, so later revisions build on accumulated evidence rather than a single score. The search spans three nested capability tiers: frozen forensic feature views and readouts (T0), training-image transformations (T1), and low-rank backbone adaptation with programmable losses (T2).

The discovered detector reaches **94.34% mean balanced accuracy** on 12 public benchmarks (848,940 images), 9.12 points above the strongest published detector. It ranks first on 9 of the 12 benchmarks, including all four excluded from search.

## Repository layout

| Path | Contents |
|---|---|
| `method/` | Search harness and language-model proposer: detector-program interface, T0/T1/T2 execution, research cards and lineage archive, promotion gates, and the program found in the main run |
| `model/` | Discovered detector weights and inference: rank-8 LoRA adapter on DINOv3-ViT-H+/16, linear readout (`head.json`), standalone inference, checksums |
| `eval/` | Evaluation protocol: benchmark manifests, released-model evaluator, per-benchmark results, and same-backbone recipe comparison |
| `docs/` | Source of the project page (`index.html` + assets), served with GitHub Pages from `main /docs` |

## Quick start: inference

```bash
pip install -r model/requirements.txt
python model/inference.py photo1.jpg generated.png            # base model is fetched from ModelScope
python model/inference.py --base /path/to/dinov3-vith16plus-pretrain-lvd1689m img.jpg   # or a local copy
```

Each image prints one JSON line with `score` (higher = more likely AI-generated), the frozen
`threshold` (−0.6158) and `fake = score >= threshold`. The score is a linear decision value, not a
calibrated probability. Preprocessing (three centre-crop views, DINOv3-H+ with merged LoRA, pooled
readout) is documented in [`model/README.md`](model/README.md).

## Reproducing the evaluation

```bash
pip install -r eval/requirements.txt

# 1) Build manifests for the benchmarks you have locally (see eval/README.md for path variables)
python eval/scripts/build_eval_manifests.py --only SynthWildX

# 2) Score the released adapter + head with the fixed threshold
python eval/scripts/eval_released.py \
  --manifest-dir eval_output/manifests --benchmark SynthWildX \
  --base /path/to/dinov3-vith16plus-pretrain-lvd1689m \
  --out eval_output/released_eval.csv
```

`eval_released.py` writes per-benchmark `n / coverage / threshold / AUROC / bACC / accuracy` rows and
a macro-average JSON. It uses the same preprocessing and scoring path as `model/inference.py` and does
not depend on internal run directories or feature caches. The full protocol — preprocessing, fixed
threshold, benchmark visibility levels, and bootstrap procedure — is in [`eval/README.md`](eval/README.md).

## Main results

Pooled balanced accuracy (%) and AUROC at the single training-selected threshold (full coverage of
848,940 images). Search visibility: **L0** — anonymous per-benchmark feedback; **L1** — aggregate
metric feedback only; **L2** — excluded from search.

| Level | Benchmark | n | bACC (%) | AUROC |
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
| | **Mean · L0 / L1 / L2 / Overall** | | **93.05 / 98.03 / 91.95 / 94.34** | |

Machine-readable results are in [`eval/results/`](eval/results/): `per_benchmark.csv`,
`sota_matrix.csv`, and `recipes_same_backbone.csv`. Per-benchmark numbers and protocol should be
cited together with `eval/README.md`.

## Running the search harness

Single-model inference and released evaluation run from this repository as-is. The complete search
loop (`method/research_harness.py --prepare`) additionally requires inputs that are not distributed
with the release — knowledge cards, train/dev manifests, feature caches, raw training images, the
DINOv3-H+ checkpoint, and evaluator/spec files. The required inputs, placeholder configs, and start
commands are listed in [`method/README.md`](method/README.md).

## Citation

```bibtex
@article{li2026forenevolve,
  title   = {ForenEvolve: Hypothesis-Driven Program Evolution
             for AI-Generated Image Detection},
  author  = {Li, Yifei and Wu, Jihang and Zhang, Yanran and
             Zheng, Yu and Chen, Lei and Zhou, Jie and Lu, Jiwen},
  journal = {arXiv preprint},
  year    = {2026}
}
```
