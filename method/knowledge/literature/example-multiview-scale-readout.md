---
id: example-multiview-scale-readout
title: Average normalised features over several fixed rescalings of the same image
kind: mechanism
status: claimed
paper:
claimed: Detectors that read only one fixed resolution are sensitive to the resolution and resampling history of the input.
verified_by:
family: frozen-vfm-probe
tags: [multiview, scale, readout, resize]
problem: A single centre crop at native resolution ties the score to the image's size and resampling history.
changes: feature (mean of L2-normalised pooled features over raw, scale_half and resize224 views, then a linear head)
depends_on: the scale_half and resize224 view caches exist for train and dev (see harness/features.py); the view set is declared in the program's `views`.
reproduce: Declare views = ("raw", "scale_half", "resize224"), L2-normalise each view, average, L2-normalise again and fit LinearProbe on the result. Compare with the raw-only baseline on the same rows.
fails_when: Very small images, where scale_half drops rows and the comparison is no longer on the same support.
---

Example entry shipped with the public release. The released detector
(`programs/cand_i3035_s1_0.py`) uses this readout on top of a LoRA-adapted
backbone.
