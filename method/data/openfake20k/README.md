# OpenFake-20K identities

The training set (20,000 rows) and dev set (4,686 rows) behind the released detector, as identities only.
No images are redistributed; `scripts/fetch_openfake20k.py` rebuilds them from the public
[OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) dataset by content hash.

| Column | Meaning |
|---|---|
| `sha256` | SHA-256 of the image's encoded bytes; the only key used for matching |
| `label` | 0 real, 1 generated |
| `generator` | generator for generated images; real-image source otherwise |
| `fmt`, `width`, `height` | container format (all JPEG) and size |
| `orig_path` | original OpenFake file name, where the upstream record kept one (empty for 1,443 rows); informational |
| `leaf`, `shard`, `idx` | position in our internal copy; used only to fix row order, which the training loop's shuffle depends on |

The training rows are a seeded, group-proportional draw (seed 0) from a JPEG-only, label-balanced pool of
OpenFake's train split, with three generator families (`flux.2-dev`, `gpt-image-1`, `grok-2-image-1212`) and a
fifth of the real-image sources held out for dev. Train and dev are disjoint by content and by group.
The images remain under OpenFake's own license and terms of use.
