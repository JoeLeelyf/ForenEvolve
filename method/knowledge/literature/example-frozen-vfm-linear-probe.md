---
id: example-frozen-vfm-linear-probe
title: Linear probe on a frozen vision foundation model as the detection baseline
kind: mechanism
status: claimed
paper: Ojha et al., "Towards Universal Fake Image Detectors that Generalize Across Generative Models", CVPR 2023
claimed: A linear classifier on frozen CLIP features generalises across generator families better than a fully trained CNN detector.
verified_by:
family: frozen-vfm-probe
tags: [frozen-vfm, probe, linear-head, baseline]
problem: Detectors trained end-to-end on one generator overfit its artefacts and fail on unseen generators.
changes: head (logistic regression on the pooled, L2-normalised feature of a frozen backbone)
depends_on: a frozen backbone whose pooled features are cached for train and dev; balanced labels.
reproduce: This is programs/baseline_linear_probe.py. Any new T0 head should be compared against it on the same rows.
fails_when: Artefacts that the frozen representation discards (e.g. sub-pixel resampling traces) cannot be recovered by any head on top of it.
---

Example entry shipped with the public release to show the schema. It is written
for this repository, not quoted from the paper, and its status stays `claimed`
until an observation from your own run tests it.
