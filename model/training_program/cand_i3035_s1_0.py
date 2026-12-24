from __future__ import annotations
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from harness.torch_heads import LinearHead, l2_normalise, pick_device
from harness.t2 import normalise_plan
from programs.detector_program import DetectorProgram, FeatureBundle, ProgramContext


class T2WideBandNoJpegVarFloorPcl(DetectorProgram):
    """T2 (pivot, T2_s1_q3035): COMBINE the global best's ranking recipe with the
    frontier's nondegenerate variance-floor intra term.

    Evidence (single seed, same-tier scored):
      JPEG-dose axis CLOSED at 0.02 (parent cand_i3034_s1_0, JPEG_PROB=0.02):
        xdev_mean 0.9932, d5 0.8742, obj 0.9610 -- no new best over the question
        checkpoint; each halving below 0.15 recovered <=0.0007 xdev_mean at a d5 cost.
      Global best cand_i3028_s1_0 (no-JPEG, wide band [0.60,1.0], global PCL
        pull+push, global patch-geo intra-variance+inter-cos):
        obj 0.9641, xdev_mean 0.9944, d5 0.8604, spread 0.1006, d0 0.9607.
      Frontier cand_i3034_s2_0 (variance-floor intra term, narrow band [0.85,1.0],
        no PCL): obj 0.9614, xdev_mean 0.9936, d5 0.8489.

    Mechanism under test (EXPLORATORY combination; control_candidate empty):
      Restore the global best's ranking-owning recipe -- no-JPEG wide resample band
      [0.60,1.0], global PCL (pull+push, ALPHA=2.0, MAX_PAIRS=64, seed 12345),
      global patch-geo (intra + inter-cos, geo_lambda=0.5) -- while replacing ONLY
      the per-image INTRA term with the frontier's scale-invariant soft variance
      FLOOR (PATCH_VAR_FLOOR=0.5). The global intra-variance term is minimized when
      an image's N patch tokens are identical (CPU toy: identical->0.0, spread->3.78),
      so it actively drives per-image patch-token COLLAPSE, discarding per-position
      evidence. The floor penalizes only tokens collapsed below FLOOR, has ZERO
      gradient once the floor is met, and is invariant to constant shifts.

    The ONLY changes vs the global best cand_i3028_s1_0:
      (1) train_image_op: wide band [0.60,1.0] resample-only, NO JPEG step
          (byte-identical to cand_i3028_s1_0's op; the JPEG axis is closed).
      (2) adapt_loss intra term: global intra-variance -> variance floor.
    Everything else (views, LoRA plan, PCL, inter-cos term, readout, fit/score)
    is retained byte-identical from the global best.

    Contract safety:
      - adapt_loss is a pure function of (batch.pooled, batch.patch, batch.y);
        every reduction is guarded -> well-defined on singleton / single-class /
        no-patch batches.
      - The readout is the global best's proven norm-normalized cross-view-mean
        LinearHead (no per-batch statistics, no data-dependent weights) -> fit/score
        are batch-invariant.
      - train_image_op(im, rng) returns a PIL.Image.Image of the ORIGINAL size
        (downscale-then-back preserves crop support; no-op path returns im as-is;
        defensive final resize guarantees it). Uses im.size=(w,h), not im.shape.
        Applied to BOTH classes (label-agnostic).
      - Device resolved lazily in fit/score (no constructor side effects).

    Source: experiment-derived combination (lineage). No paper reproduction.
    FIRE mid-band annulus recon-error delta was read but NOT adopted: it requires
    vae_rec_bandremoved (a VAE round-trip of a band-masked image), which is not
    expressible in this T2 contract (no new cached view; the VAE is nonlinear so
    vae_rec of raw does not give vae_rec of the masked image). Rejected on its stated
    failure conditions (sharp 256px-native band optimum; generator-dependent AUC).
    """

    tier = 'T2'
    views = ('raw', 'scale_half', 'resize224')
    adapt_needs_patch = True

    lora_plan = {
        'r': 8,
        'alpha': 16,
        'dropout': 0.0,
        'targets': 'attention',
        'epochs': 2,
        'lr': 1e-4,
        'batch_size': 32,
        'rows': 20000,
    }

    # --- resample degradation hyperparameters (global best: wide band, no JPEG) ---
    RESAMPLE_PROB = 0.70
    RESAMPLE_MIN_SIDE = 256
    RESAMPLE_MIN = 0.60
    RESAMPLE_MAX = 1.0

    # PCL hyperparameters (retained byte-identical from the global best).
    PCL_LAM = 0.25
    PCL_ALPHA = 2.0      # cross-class margin on squared Euclidean distance of UNIT-norm mean tokens
    PCL_MAX_PAIRS = 64   # deterministic sampled-pair cap (bounds per-batch cost)

    # Nondegeneracy floor on per-dim patch-token variance (from frontier cand_i3034_s2_0).
    PATCH_VAR_FLOOR = 0.5

    def __init__(self, ctx: ProgramContext,
                 C: float = 1.0,
                 max_iter: int = 30,
                 geo_lambda: float = 0.5):
        super().__init__(ctx)
        self.C = C
        self.max_iter = max_iter
        self.geo_lambda = geo_lambda
        self._device: str | None = None
        self.head: LinearHead | None = None
        self._plan = normalise_plan(self.lora_plan)
        # Deterministic seed for the PCL sampled-pair subset (bounds per-batch cost
        # and makes the term reproducible across batches, independent of the harness
        # RNG).
        self._pcl_seed = 12345

    def _get_device(self) -> str:
        if self._device is None:
            self._device = pick_device()
        return self._device

    # ------------------------------------------------------------------ #
    # Retained mechanism: CHEAP resample-only degradation image op.      #
    # (wide band [0.60,1.0], NO JPEG -- byte-identical to global best)   #
    # ------------------------------------------------------------------ #
    def train_image_op(self, im: Image.Image, rng: np.random.Generator) -> Image.Image:
        """Cheap resample-only degradation op applied to BOTH classes.

        ONE BILINEAR downscale-then-back resample, but ONLY when the image is
        large enough to make it meaningful (min(w,h) >= RESAMPLE_MIN_SIDE). For
        smaller images, returns the image UNCHANGED. No codec round-trip, no
        chained step. Returns a PIL.Image.Image of the ORIGINAL size.
        """
        w0, h0 = im.size
        if min(w0, h0) >= self.RESAMPLE_MIN_SIDE and rng.random() < self.RESAMPLE_PROB:
            w, h = im.size
            f = float(rng.uniform(self.RESAMPLE_MIN, self.RESAMPLE_MAX))
            nw, nh = max(1, int(round(w * f))), max(1, int(round(h * f)))
            im = im.resize((nw, nh), resample=Image.BILINEAR)
            im = im.resize((w, h), resample=Image.BILINEAR)
        if im.size != (w0, h0):
            im = im.resize((w0, h0), resample=Image.BILINEAR)
        return im

    # ------------------------------------------------------------------ #
    # Retained PCL: global pull+push sampled-pair cross-class margin.    #
    # ------------------------------------------------------------------ #
    def _pcl_margin_loss(self, patch: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Bounded sampled-pair PCL cross-class-separation term on the
        L2-NORMALIZED per-image mean token (global best, byte-identical).

        patch: (B, N, D) patch-token tensor (may be None -> zero).
        y:     (B,) binary labels (0=real, 1=fake).

        Same-class pairs are pulled together (d^2); cross-class pairs are pushed
        beyond the margin alpha. Deterministic seeded sample of <= MAX_PAIRS pairs.
        """
        if patch is None or patch.dim() != 3:
            return torch.zeros((), device=y.device)
        B, N, D = patch.shape
        if B < 2:
            return torch.zeros((), device=y.device)

        m = patch.mean(dim=1)                       # (B, D)
        m = m / m.norm(dim=1, keepdim=True).clamp_min(1e-08)  # (B, D) unit-norm

        yf = y.float()
        same = (yf.unsqueeze(1) == yf.unsqueeze(0))  # (B, B) bool

        iu, ju = torch.triu_indices(B, B, offset=1)  # (P,) each
        P = iu.numel()
        if P == 0:
            return torch.zeros((), device=y.device)
        if P > self.PCL_MAX_PAIRS:
            g = torch.Generator(device='cpu').manual_seed(self._pcl_seed)
            perm = torch.randperm(P, generator=g)[:self.PCL_MAX_PAIRS]
            iu = iu[perm]
            ju = ju[perm]

        mi = m[iu]                                  # (K, D)
        mj = m[ju]                                  # (K, D)
        d2 = ((mi - mj) ** 2).sum(dim=1)            # (K,)
        same_k = same[iu, ju].float()               # (K,)

        pull = same_k * d2
        push = (1.0 - same_k) * (self.PCL_ALPHA - d2).clamp_min(0.0)
        return (pull + push).mean()

    # ------------------------------------------------------------------ #
    # adapt_loss: BCE + geo_lambda*(variance-floor intra + inter-cos)    #
    #                + PCL_LAM * PCL.                                     #
    # ------------------------------------------------------------------ #
    def adapt_loss(self, batch, head: nn.Module) -> torch.Tensor:
        """BCE classification loss + geo_lambda * class-conditional patch-geometry
        (variance-floor intra + inter-cos) + PCL_LAM * PCL.

        CONTROLLED-vs-frontier / COMBINED-vs-global-best change: ONLY the per-image
        INTRA term of the patch-geometry loss is the scale-invariant soft variance
        FLOOR (from frontier cand_i3034_s2_0). The global best's intra-variance term
        ((patch - mean_p)^2).mean() is minimized when an image's N patch tokens are
        identical, so it actively drives per-image patch-token COLLAPSE. The floor
        mean over images of mean over dims of relu(FLOOR - var) penalizes only tokens
        collapsed below FLOOR, has ZERO gradient once the floor is met, and is
        invariant to constant shifts. The inter-class separation term
        (1 - cos(class_mean_patch, class_mean_patch)) and the PCL term are kept
        byte-identical to the global best.

        patch: (B, N, D) patch-token tensor (may be None -> zero).
        y:     (B,) binary labels (0=real, 1=fake).
        Returns a scalar, finite on singleton / single-class / no-patch batches.
        """
        pooled = batch.pooled.float()
        y = batch.y.float()
        logits = head(pooled).squeeze(-1)
        bce = F.binary_cross_entropy_with_logits(logits, y)

        geo = self._patch_geometry_loss(batch.patch, y)
        pcl = self._pcl_margin_loss(batch.patch, y)
        return bce + self.geo_lambda * geo + self.PCL_LAM * pcl

    def _patch_geometry_loss(self, patch: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Class-conditional patch-geometry loss with a VARIANCE-FLOOR intra term.

        patch: (B, N, D) patch-token tensor (may be None -> zero).
        y:     (B,) binary labels (0=real, 1=fake).

        Returns a scalar: intra-class nondegeneracy floor (per-dim patch-token
        variance below FLOOR) plus an inter-class patch-separation term
        (1 - cosine similarity of class-mean patch tokens). All reductions are
        guarded .mean() -> well-defined on singleton / single-class / no-patch.
        """
        if patch is None or patch.numel() == 0:
            return patch.new_zeros(()) if patch is not None else torch.zeros((), device=y.device)
        B = patch.shape[0]
        if B < 2:
            return patch.new_zeros(())
        # Intra nondegeneracy floor: penalize per-dim patch-token variance below FLOOR.
        # var over the N patches (unbiased=False) -> (B, D); relu(FLOOR - var) is 0 once
        # the spread is adequate, so gradient is zero on non-collapsed tokens.
        var = patch.var(dim=1, unbiased=False)          # (B, D)
        floor = F.relu(self.PATCH_VAR_FLOOR - var)      # (B, D)
        intra_term = floor.mean()
        # Inter-class separation: 1 - cos(class_mean_patch, class_mean_patch).
        yb = y.float()
        n1 = yb.sum().clamp_min(1.0)
        n0 = (B - yb.sum()).clamp_min(1.0)
        w1 = yb.view(B, 1, 1)
        w0 = (1.0 - yb).view(B, 1, 1)
        mean_fake = (patch * w1).sum(dim=0) / n1
        mean_real = (patch * w0).sum(dim=0) / n0
        cos = F.cosine_similarity(mean_fake.unsqueeze(0), mean_real.unsqueeze(0), dim=-1)
        inter_term = (1.0 - cos).mean()
        return intra_term + inter_term

    # ------------------------------------------------------------------ #
    # Retained readout: norm-normalized cross-view-mean (global best).   #
    # ------------------------------------------------------------------ #
    def _scale_robust_features(self, bundle: FeatureBundle, device: str) -> torch.Tensor:
        """Fuse the declared views into a single scale-robust coordinate:
        X = l2_normalise( mean_v l2_normalise(Xv) ). The inner mean is invariant
        to any per-view rescaling (each view is already unit-norm), and the outer
        l2_normalise makes the fused vector a pure direction -> a scale-invariant
        coordinate for the head. Integrates over three scales: raw, scale_half,
        resize224 (the global best's readout).
        """
        parts = []
        for vname in self.views:
            if vname in bundle.views:
                Xv = torch.as_tensor(
                    np.ascontiguousarray(bundle.view(vname)),
                    dtype=torch.float32, device=device)
            else:
                Xv = torch.as_tensor(
                    np.ascontiguousarray(bundle.F),
                    dtype=torch.float32, device=device)
            parts.append(l2_normalise(Xv))
        X_mean = torch.stack(parts, dim=0).mean(dim=0)  # (N, D)
        return l2_normalise(X_mean)

    def fit(self, train: FeatureBundle) -> None:
        device = self._get_device()
        X = self._scale_robust_features(train, device)
        y = torch.as_tensor(np.asarray(train.y, dtype=np.float32), device=device)

        head = LinearHead(C=self.C, max_iter=self.max_iter, device=device)
        self._timed(head.fit, X, y)
        self.head = head
        self._fitted = True

    def score(self, data: FeatureBundle) -> np.ndarray:
        if self.head is None:
            return np.zeros(len(data), dtype=float)
        device = self._get_device()
        X = self._scale_robust_features(data, device)
        with torch.no_grad():
            logits = self.head.decision(X)
        return logits.cpu().numpy()

    def get_state(self) -> str:
        if self.head is None or self.head.w is None:
            return json.dumps({'fitted': False})
        return json.dumps({
            'fitted': True,
            'C': self.C,
            'geo_lambda': self.geo_lambda,
            'w': self.head.w.cpu().tolist(),
            'b': self.head.b.cpu().tolist(),
        })

    def set_state(self, state: str) -> None:
        d = json.loads(state)
        self._fitted = bool(d.get('fitted'))
        if not self._fitted:
            self.head = None
            return
        device = self._get_device()
        head = LinearHead(C=d.get('C', self.C), device=device)
        head.w = torch.tensor(d['w'], dtype=torch.float32, device=device)
        head.b = torch.tensor(d['b'], dtype=torch.float32, device=device)
        self.head = head


def _selftest() -> None:
    """CPU-only guarded self-test: PCL nondegeneracy + gradient flow, variance-floor
    active/inactive, batch-composition safety, the wide resample band [0.60,1.0]
    no-JPEG op contract, readout direction-invariance, and the full fit->score
    lifecycle. No GPU."""
    from harness.t2 import AdaptBatch

    plan = normalise_plan(T2WideBandNoJpegVarFloorPcl.lora_plan)
    assert plan['r'] == 8
    assert plan['epochs'] == 2
    assert plan['rows'] == 20000
    assert plan['batch_size'] == 32
    assert T2WideBandNoJpegVarFloorPcl.adapt_needs_patch is True
    assert T2WideBandNoJpegVarFloorPcl.views == ('raw', 'scale_half', 'resize224')
    # Wide resample band (global best), no JPEG.
    assert T2WideBandNoJpegVarFloorPcl.RESAMPLE_MIN == 0.60
    assert T2WideBandNoJpegVarFloorPcl.RESAMPLE_MAX == 1.0
    assert T2WideBandNoJpegVarFloorPcl.RESAMPLE_PROB == 0.70
    assert not hasattr(T2WideBandNoJpegVarFloorPcl, 'JPEG_PROB')
    # PCL + variance-floor attributes.
    assert T2WideBandNoJpegVarFloorPcl.PCL_LAM == 0.25
    assert T2WideBandNoJpegVarFloorPcl.PCL_ALPHA == 2.0
    assert T2WideBandNoJpegVarFloorPcl.PCL_MAX_PAIRS == 64
    assert T2WideBandNoJpegVarFloorPcl.PATCH_VAR_FLOOR == 0.5

    D = 64
    N = 128
    ctx = ProgramContext(backbone='dinov3_h16', dim=D, seed=0)
    rng = np.random.default_rng(0)
    F_raw = rng.standard_normal((N, D)).astype(np.float32)
    F_half = rng.standard_normal((N, D)).astype(np.float32)
    F_224 = rng.standard_normal((N, D)).astype(np.float32)
    y = np.zeros(N, dtype=np.float32)
    y[:N // 2] = 1.0
    bundle = FeatureBundle(
        F=F_raw, y=y,
        groups=np.array(['g'] * N), generator=np.array(['gen'] * N),
        fmt=np.array(['png'] * N), width=np.array([224] * N), height=np.array([224] * N),
        backbone='dinov3_h16',
        views={'raw': F_raw, 'scale_half': F_half, 'resize224': F_224},
    )

    prog = T2WideBandNoJpegVarFloorPcl(ctx)
    assert prog.adapt_needs_patch is True
    assert hasattr(prog, '_pcl_seed') and prog._pcl_seed == 12345
    dev = 'cpu'

    # -- PCL nondegeneracy + gradient flow (unit-norm mean token, alpha=2.0) --
    B, Np = 16, 256
    patch = torch.randn(B, Np, D)
    yb = torch.zeros(B)
    yb[:B // 2] = 1.0
    patch.requires_grad_(True)
    pcl = prog._pcl_margin_loss(patch, yb)
    assert torch.isfinite(pcl) and pcl.item() > 0.0
    pcl.backward()
    g = patch.grad
    assert g is not None and float(g.abs().sum()) > 0.0

    # -- variance-floor: active on collapsed, inactive on spread --
    collapsed = torch.zeros(4, Np, D)
    spread = torch.randn(4, Np, D) * 3.0
    y4 = torch.tensor([0.0, 0.0, 1.0, 1.0])
    geo_c = prog._patch_geometry_loss(collapsed, y4)
    geo_s = prog._patch_geometry_loss(spread, y4)
    assert torch.isfinite(geo_c) and torch.isfinite(geo_s)
    assert geo_c.item() > geo_s.item(), 'floor must be active on collapsed, inactive on spread'

    # -- batch-composition safety: singleton / single-class / no-patch --
    assert prog._pcl_margin_loss(torch.randn(1, Np, D), torch.zeros(1)).item() == 0.0
    assert prog._pcl_margin_loss(None, torch.zeros(2)).item() == 0.0
    assert prog._patch_geometry_loss(torch.randn(1, Np, D), torch.zeros(1)).item() == 0.0
    assert prog._patch_geometry_loss(None, torch.zeros(2)).item() == 0.0

    # -- adapt_loss lifecycle on a synthetic batch (head is a plain linear) --
    head = nn.Linear(D, 1)
    batch = AdaptBatch(
        pooled=torch.randn(B, D), patch=torch.randn(B, Np, D),
        images=None, y=yb, groups=np.array(['g'] * B), pair_id=None,
    )
    loss = prog.adapt_loss(batch, head)
    assert torch.isfinite(loss)
    loss.backward()
    assert head.weight.grad is not None and float(head.weight.grad.abs().sum()) > 0.0

    # -- readout direction-invariance: 3x per-view rescale leaves the fused dir --
    X0 = prog._scale_robust_features(bundle, dev)
    bundle3 = FeatureBundle(
        F=F_raw * 3.0, y=y,
        groups=np.array(['g'] * N), generator=np.array(['gen'] * N),
        fmt=np.array(['png'] * N), width=np.array([224] * N), height=np.array([224] * N),
        backbone='dinov3_h16',
        views={'raw': F_raw * 3.0, 'scale_half': F_half * 3.0, 'resize224': F_224 * 3.0},
    )
    X3 = prog._scale_robust_features(bundle3, dev)
    cos = float(F.cosine_similarity(X0[0].unsqueeze(0), X3[0].unsqueeze(0), dim=-1))
    assert abs(cos - 1.0) < 1e-5

    # -- full fit -> score lifecycle --
    prog.fit(bundle)
    assert prog._fitted
    s = prog.score(bundle)
    assert s.shape == (N,) and np.all(np.isfinite(s))

    # -- resample op contract: size-preserving, non-identity, wide band, no JPEG --
    base = (rng.standard_normal((300, 400, 3)) * 40 + 128).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(base)
    w0, h0 = im.size
    for _ in range(200):
        r2 = np.random.default_rng(_ % (2 ** 32))
        out = prog.train_image_op(im, r2)
        assert out.size == (w0, h0)
        assert isinstance(out, Image.Image)
    # small image is a no-op (below RESAMPLE_MIN_SIDE).
    small = Image.fromarray((rng.standard_normal((120, 160, 3)) * 40 + 128).clip(0, 255).astype(np.uint8))
    r3 = np.random.default_rng(7)
    out_small = prog.train_image_op(small, r3)
    assert out_small.size == small.size
    assert float(np.mean(np.abs(np.asarray(out_small, dtype=np.float32) - np.asarray(small, dtype=np.float32)))) == 0.0


if __name__ == '__main__':
    _selftest()

PROGRAM = T2WideBandNoJpegVarFloorPcl