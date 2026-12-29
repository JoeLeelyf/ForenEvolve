---
id: example-lora-backbone-adaptation
title: Low-rank adaptation of the frozen backbone's attention projections
kind: mechanism
status: claimed
paper: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022
claimed: Low-rank updates to attention projections reach close to full fine-tuning quality with a small fraction of trainable parameters.
verified_by:
family: supervised-general
tags: [lora, adaptation, t2, attention]
problem: A frozen representation may not separate generated from real images well enough for any readout head.
changes: backbone (rank-r LoRA on attention q/k/v/o, trained with a linear head; base weights frozen)
depends_on: T2 capability; a dinov3_h16 backbone; a lora_plan within harness/t2.py limits (r<=32, epochs<=4, rows<=train_rows).
reproduce: Declare tier = "T2" and lora_plan = dict(r=8, alpha=16, targets="attention", epochs=2, lr=1e-4, batch_size=32, rows=20000). Keep the readout identical to a T0 control so the change is attributable.
fails_when: Too many epochs or too high a rank fits the training generators and loses the held-out collections; always read the held-out deltas, not train/dev alone.
---

Example entry shipped with the public release, written for this repository.
