"""GPU-resident heads. The reason the T0 tier is fast enough to evolve against.

The first version of this harness fitted heads with scikit-learn, which put the
entire inner loop on the CPU and left six A100s idle. A linear head took 1.5 s
and an MLP took roughly 108 s, so the proposer spent most of its budget waiting
on prototypes rather than forming hypotheses. Since the features are already
cached, the only work left in a T0 candidate *is* the head — so that is what
has to move.

``LinearHead`` is written to match ``sklearn.linear_model.LogisticRegression``
rather than to be merely similar, because the archive already contains
sklearn-measured baselines and a silent change in the objective would make the
history incomparable. sklearn minimises

    sum_i log_loss_i + (1 / 2C) * ||w||^2

which is a *sum*, not a mean, so the equivalent mean-form penalty carries an
extra 1/n. Getting that wrong shifts effective regularisation by a factor of
tens of thousands and looks like a mechanism result.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn


def pick_device() -> str:
    """A training card, never one of the two serving the proposer."""
    if not torch.cuda.is_available():
        return "cpu"
    allowed = os.environ.get("TRAIN_GPUS", "")
    if allowed:
        first = allowed.split(",")[0].strip()
        if first.isdigit() and int(first) < torch.cuda.device_count():
            return f"cuda:{first}"
    return "cuda:0"


def as_tensor(F: np.ndarray, device: str) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(F), dtype=torch.float32, device=device)


def l2_normalise(X: torch.Tensor) -> torch.Tensor:
    return X / X.norm(dim=1, keepdim=True).clamp_min(1e-8)


class LinearHead:
    """Logistic regression on the GPU, matching sklearn's objective.

    Solved by damped Newton (IRLS) rather than L-BFGS, for two reasons. The
    first is forced: ``torch.optim.LBFGS`` calls ``Tensor.dot`` internally, and
    on this machine cuBLAS's 1-D dot path aborts the process with SIGFPE
    (torch 2.10.0+cu128, driver 570, A100). Elementwise and gemm paths are
    fine, so anything built from those works.

    The second is that it is better anyway: the objective is convex and smooth,
    so Newton reaches the exact optimum in under ten iterations and the result
    is the same point sklearn's lbfgs solver converges to — which is what keeps
    the GPU numbers comparable to the sklearn-measured history.

    Cost is one d x d solve per iteration. At d = 1280 that is negligible; for
    very wide features it would not be, so ``max_dim_for_newton`` falls back to
    full-batch Adam instead of silently getting slow.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 25,
        tol: float = 1e-7,
        device: str | None = None,
        max_dim_for_newton: int = 6000,
    ):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.device = device or pick_device()
        self.max_dim_for_newton = max_dim_for_newton
        self.w: torch.Tensor | None = None
        self.b: torch.Tensor | None = None
        self.n_iter_: int = 0

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> "LinearHead":
        n, d = X.shape
        if d > self.max_dim_for_newton:
            return self._fit_adam(X, y, sample_weight)

        # The Newton iteration runs in float64. In float32 the update never
        # settles below a useful tolerance — it bounces around 1e-4 and burns
        # every iteration without converging — and the resulting optimum drifts
        # from sklearn's by enough (about 0.002 AUROC) to be mistaken for a
        # mechanism effect. The solve is 1281x1281, so fp64 costs milliseconds.
        Xd = X.double()
        yd = y.double()
        ones = torch.ones(n, 1, device=X.device, dtype=torch.float64)
        Z = torch.cat([Xd, ones], dim=1)
        p_dim = d + 1
        penalty = torch.ones(p_dim, device=X.device, dtype=torch.float64) / self.C
        penalty[-1] = 0.0

        sw = (
            sample_weight.double()
            if sample_weight is not None
            else torch.ones(n, device=X.device, dtype=torch.float64)
        )
        # sklearn's objective is a *sum* of per-sample losses, so weights are
        # renormalised to keep their total equal to n.
        sw = sw * (n / sw.sum())

        theta = torch.zeros(p_dim, device=X.device, dtype=torch.float64)
        eye = torch.eye(p_dim, device=X.device, dtype=torch.float64)

        for it in range(self.max_iter):
            logits = Z @ theta
            p = torch.sigmoid(logits)
            grad = Z.T @ (sw * (p - yd)) + penalty * theta

            s = (sw * p * (1 - p)).clamp_min(1e-10)
            H = (Z * s.unsqueeze(1)).T @ Z + torch.diag(penalty)
            H = H + 1e-10 * eye

            try:
                step = torch.linalg.solve(H, grad)
            except Exception:
                step = torch.linalg.lstsq(H, grad.unsqueeze(1)).solution.squeeze(1)

            theta = theta - step
            self.n_iter_ = it + 1
            if float(step.abs().max()) < self.tol:
                break

        self.w = theta[:d].to(X.dtype).contiguous()
        self.b = theta[d : d + 1].to(X.dtype).contiguous()
        return self

    def _fit_adam(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        sample_weight: torch.Tensor | None,
        epochs: int = 2000,
        lr: float = 1e-2,
    ) -> "LinearHead":
        """Fallback for features too wide for a d x d solve."""
        n, d = X.shape
        w = torch.zeros(d, device=X.device, requires_grad=True)
        b = torch.zeros(1, device=X.device, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=lr)
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            logits = (X * w).sum(dim=1) + b
            per = loss_fn(logits, y)
            data = (
                (per * sample_weight).sum() / sample_weight.sum() * n
                if sample_weight is not None
                else per.sum()
            )
            # (w * w).sum() rather than w @ w: cuBLAS's 1-D dot path aborts the
            # process on this driver/toolkit pairing.
            (data + (w * w).sum() / (2.0 * self.C)).backward()
            opt.step()
        self.w = w.detach()
        self.b = b.detach()
        self.n_iter_ = epochs
        return self

    def decision(self, X: torch.Tensor) -> torch.Tensor:
        if self.w is None:
            return torch.zeros(len(X), device=X.device)
        return (X * self.w).sum(dim=1) + self.b


class MLPHead:
    """A small MLP trained with Adam. Full-batch unless the data is large.

    Kept deliberately plain: this is a component a proposed program composes
    with, not a mechanism in itself.
    """

    def __init__(
        self,
        hidden: tuple[int, ...] = (256,),
        weight_decay: float = 1e-4,
        lr: float = 1e-3,
        epochs: int = 300,
        batch_size: int | None = None,
        dropout: float = 0.0,
        seed: int = 0,
        device: str | None = None,
    ):
        self.hidden = hidden
        self.weight_decay = weight_decay
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.seed = seed
        self.device = device or pick_device()
        self.net: nn.Module | None = None

    def _build(self, d: int) -> nn.Module:
        layers: list[nn.Module] = []
        prev = d
        for h in self.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            if self.dropout:
                layers.append(nn.Dropout(self.dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> "MLPHead":
        torch.manual_seed(self.seed)
        self.net = self._build(X.shape[1]).to(X.device)
        opt = torch.optim.AdamW(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")
        n = len(X)
        bs = self.batch_size or n
        g = torch.Generator(device="cpu").manual_seed(self.seed)

        self.net.train()
        for _ in range(self.epochs):
            order = (
                torch.randperm(n, generator=g).to(X.device) if bs < n
                else torch.arange(n, device=X.device)
            )
            for s in range(0, n, bs):
                idx = order[s : s + bs]
                opt.zero_grad(set_to_none=True)
                per = loss_fn(self.net(X[idx]).squeeze(-1), y[idx])
                if sample_weight is not None:
                    sw = sample_weight[idx]
                    loss = (per * sw).sum() / sw.sum()
                else:
                    loss = per.mean()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def decision(self, X: torch.Tensor) -> torch.Tensor:
        if self.net is None:
            return torch.zeros(len(X), device=X.device)
        return self.net(X).squeeze(-1)
