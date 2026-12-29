"""Frozen backbone plus a single linear head — the baseline everything answers to.

This is the analogue of Meta-Harness's ``no_memory``: the cheapest thing that
works, and the thing a proposed mechanism has to beat before it is interesting.

It is not a straw man. "Simplicity Prevails" (arXiv 2602.01738) reports a frozen
PE-Core with one linear layer at 0.959 on Chameleon, ahead of methods that
fine-tune with LoRA. Assume this baseline is strong and design against it.

The head runs on the GPU (see ``harness.torch_heads``) and reproduces sklearn's
objective, so the numbers stay comparable to the sklearn-measured history while
costing milliseconds instead of seconds.
"""

from __future__ import annotations

import json

import numpy as np

from harness.torch_heads import LinearHead, l2_normalise, pick_device
from programs.detector_program import DetectorProgram, FeatureBundle, ProgramContext


class LinearProbe(DetectorProgram):
    """L2-normalised features into logistic regression."""

    tier = "T0"

    def __init__(self, ctx: ProgramContext, C: float = 1.0, max_iter: int = 30):
        super().__init__(ctx)
        self.C = C
        self.max_iter = max_iter
        self.device = pick_device()
        self.head: LinearHead | None = None

    def fit(self, train: FeatureBundle) -> None:
        X, y = train.tensors(self.device)
        head = LinearHead(C=self.C, max_iter=self.max_iter, device=self.device)
        self._timed(head.fit, l2_normalise(X), y)
        self.head = head
        self._fitted = True

    def score(self, data: FeatureBundle) -> np.ndarray:
        if self.head is None:
            # Cold start: no information, so return a constant. AUROC of a
            # constant is 0.5, which is the honest answer for an unfitted model.
            return np.zeros(len(data), dtype=float)
        X, _ = data.tensors(self.device)
        return self.head.decision(l2_normalise(X)).cpu().numpy()

    def get_state(self) -> str:
        if self.head is None or self.head.w is None:
            return json.dumps({"fitted": False})
        return json.dumps(
            {
                "fitted": True,
                "C": self.C,
                "w": self.head.w.cpu().tolist(),
                "b": self.head.b.cpu().tolist(),
            }
        )

    def set_state(self, state: str) -> None:
        import torch

        d = json.loads(state)
        self._fitted = bool(d.get("fitted"))
        if not self._fitted:
            self.head = None
            return
        head = LinearHead(C=d["C"], device=self.device)
        head.w = torch.tensor(d["w"], dtype=torch.float32, device=self.device)
        head.b = torch.tensor(d["b"], dtype=torch.float32, device=self.device)
        self.head = head


PROGRAM = LinearProbe
