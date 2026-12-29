"""Frozen-backbone feature extraction over a dictionary of *views*.

Three backbones are supported and all three are local; nothing downloads.
They are frozen by design: holding the representation fixed is what keeps a
DetectorProgram's gain attributable to its mechanism rather than to a bigger
encoder.

Preprocessing is a **native-scale centre crop, never a whole-image resize.**
That is not a style choice. Measured on this pool, image dimensions alone
separate the classes at held-out AUROC 0.9913: reals are camera-native
(4000x6000, 3024x4032) and fakes are generator-native (45% exactly 1024x1024).
Resizing a whole image to 224 encodes its original size in the resampling
ratio, so a resize-based pipeline hands the model the label. Cropping at native
scale makes the dimensions structurally unobservable. Images whose short side is
below the crop are dropped rather than upscaled; at crop 224 upscaling would
fire on 2,046 reals and 0 fakes.

**Why views exist.** A program that only ever sees one pooled feature vector can
only propose new heads. The published lines this work has to compete with do not
differ in their heads — DDA changes what the training pairs *are* (real versus
its own VAE reconstruction), DIRE and DRCT key on reconstruction error, NPR and
FreqNet read upsampling and spectral traces, PatchCraft works locally. All of
those are pixel-level operations, so none of them are expressible over a cached
pooled vector.

Rather than pay 20-40 minutes per candidate to work on pixels, the pixel-level
transforms are computed once and their features cached. The action space of the
cheap tier is then the *set of views*, and a program composes over them:
a DDA-style residual is ``raw - vae_rec``, an NPR-style detector reads
``highpass``, a scale-robust one compares ``raw`` against ``scale_half``.
"""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from harness.mds import ShardReader, load_index

Image.MAX_IMAGE_PIXELS = None

MDS_AIGI_ROOT = os.environ.get(
    "MDS_AIGI_ROOT", "data/mds/aigi"
)
VAE_PATH = os.environ.get(
    "SD21_VAE", "data/vae_sd21"
)

# 224 is the only size all three backbones take natively: CLIP ViT-L/14 is fixed
# at 224, DINOv2 patch-14 wants a multiple of 14 (16x14), DINOv3 patch-16 wants
# a multiple of 16 (14x16). Using one size keeps the three comparable, which is
# the point of running them side by side.
CROP = 224

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Format-robustness variants. Applied to the *whole* image before cropping, so
# that JPEG block boundaries stay aligned to the original grid the way they
# would in a real re-encoding pipeline.
#
# Note what is deliberately absent: a "convert everything to PNG" variant. PNG
# is lossless, so re-packing already-decoded pixels as PNG changes nothing —
# it is a no-op, not a transform. The axis that actually probes robustness is
# lossy re-encode strength, plus stratifying a unified-format score by the
# image's *original* container, which is where the real gaps show up.
RECODE_VARIANTS: dict[str, dict | None] = {
    "native": None,
    "jpeg_q95": {"format": "JPEG", "quality": 95, "subsampling": 0},
    "jpeg_q75": {"format": "JPEG", "quality": 75, "subsampling": 0},
    "jpeg_q50": {"format": "JPEG", "quality": 50, "subsampling": 0},
    "webp_q80": {"format": "WEBP", "quality": 80},
}


def recode(im: Image.Image, spec: dict | None) -> Image.Image:
    """Round-trip an image through a lossy container. ``None`` returns it unchanged."""
    if spec is None:
        return im
    buf = io.BytesIO()
    im.save(buf, **spec)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ── Views ──────────────────────────────────────────────────────────────────
# A view is a GPU transform from a [0,1] RGB crop to another [0,1] RGB crop (or
# to a feature-space marker handled specially). Transforms run on the batch
# after loading so that heavy ones like the VAE use the GPU rather than the
# dataloader workers.

_VAE = {}


def _vae(device: str):
    """SD 2.1 VAE, loaded once per device. Used for the reconstruction view."""
    if device not in _VAE:
        from diffusers import AutoencoderKL

        _VAE[device] = (
            AutoencoderKL.from_pretrained(VAE_PATH, torch_dtype=torch.float16)
            .to(device)
            .eval()
            .requires_grad_(False)
        )
    return _VAE[device]


@torch.no_grad()
def view_vae_rec(x: torch.Tensor) -> torch.Tensor:
    """Encode and decode through the SD 2.1 VAE.

    This is the view that makes the DDA / DIRE / DRCT line expressible. Those
    methods all key on what a latent autoencoder does to an image: a generated
    image already lives in the decoder's range, so round-tripping it changes
    little, while a camera photo carries detail the latent cannot represent and
    comes back measurably altered. A program reads that as ``raw - vae_rec``.

    The crop is reconstructed rather than the full image. DDA reconstructs whole
    images, but the residual it exploits is a local property of the decoder, and
    reconstructing 4000x6000 originals for every sample is not affordable at
    this tier.
    """
    vae = _vae(str(x.device))
    z = x.mul(2).sub(1).half()
    lat = vae.encode(z).latent_dist.mode() * vae.config.scaling_factor
    out = vae.decode(lat / vae.config.scaling_factor).sample
    return out.float().add(1).div(2).clamp(0, 1)


def _gaussian_kernel(sigma: float, device: str, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(3 * sigma))
    t = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(t**2) / (2 * sigma**2))
    return k / k.sum()


@torch.no_grad()
def view_highpass(x: torch.Tensor, sigma: float = 1.2) -> torch.Tensor:
    """Image minus its Gaussian blur, re-centred to [0,1].

    The view for the NPR / FreqNet / SAFE line, which reads upsampling and
    spectral traces rather than content. Subtracting a blur leaves exactly the
    band those methods look at, and removes the semantics that dominate a frozen
    backbone's response.
    """
    k = _gaussian_kernel(sigma, str(x.device), x.dtype)
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    pad = k.numel() // 2
    blur = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kx, groups=c)
    blur = F.conv2d(F.pad(blur, (0, 0, pad, pad), mode="reflect"), ky, groups=c)
    return (x - blur).mul(4.0).add(0.5).clamp(0, 1)


@torch.no_grad()
def view_npr(x: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbour up/down resampling residual.

    Proposed by the collector from ``npr-upsampling-residual``. The formula is
    the paper's, kept exactly: downscale by 2 and upscale by 2, both with
    *nearest* interpolation, and take the difference. Any generator whose
    decoder ends in transposed convolutions or pixel-shuffle leaves a periodic
    signature that survives this operation, while a camera image mostly does
    not. Using bilinear here would smooth away the very thing it is meant to
    expose, which is why the interpolation mode is not a tunable.

    A claim until measured here: reported results are on 2022-era GANs and
    early diffusion, and this pool is mostly 2024-2026 generators.
    """
    down = F.interpolate(x, scale_factor=0.5, mode="nearest")
    up = F.interpolate(down, size=x.shape[-2:], mode="nearest")
    return (x - up).mul(4.0).add(0.5).clamp(0, 1)


@torch.no_grad()
def view_median_res(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Image minus its median filter: the checkerboard-artefact residual.

    From ``checkerboard-median-residual-spectrum-view``. A median filter removes
    impulsive, high-frequency structure while preserving edges, so the residual
    isolates exactly the periodic grid artefacts that upsampling stacks leave
    behind — and, unlike the Gaussian high-pass already cached, it does not also
    keep ordinary edge energy.
    """
    pad = k // 2
    if k < 1 or k % 2 == 0:
        raise ValueError("median window must be positive and odd")
    patches = F.unfold(F.pad(x, (pad,) * 4, mode="reflect"), kernel_size=k)
    b, _, npix = patches.shape
    # CUDA median-with-indices is rejected in deterministic mode. Sorting the
    # odd-sized window returns the identical order statistic without that op.
    med = patches.view(b, x.shape[1], k * k, npix).sort(dim=2, stable=True).values[:, :, k * k // 2]
    med = med.view(b, x.shape[1], x.shape[2], x.shape[3])
    return (x - med).mul(6.0).add(0.5).clamp(0, 1)


@torch.no_grad()
def view_dct_log(x: torch.Tensor) -> torch.Tensor:
    """Log magnitude of the 2-D frequency spectrum, standardised per image.

    From ``dct-log-spectrum-view``. The entry specifies a DCT; a real FFT is
    used instead because torch has no batched DCT and the magnitude spectrum
    carries the same periodic-artefact information. That substitution is
    recorded here rather than hidden: if this view works, the difference is
    worth testing before the result is attributed to the paper's formulation.

    The output is packed back into three channels so the frozen backbone, which
    expects an image, can read it at all. That is a real distortion — the
    backbone was never trained on spectra — and is part of what is being tested.
    """
    spec = torch.fft.rfft2(x.float(), norm="ortho")
    mag = torch.log10(spec.abs() + 1e-6)
    mag = F.interpolate(mag, size=x.shape[-2:], mode="bilinear", align_corners=False)
    mean = mag.mean(dim=(2, 3), keepdim=True)
    std = mag.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    return ((mag - mean) / std).mul(0.25).add(0.5).clamp(0, 1)


GPU_VIEWS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "raw": lambda x: x,
    "vae_rec": view_vae_rec,
    "highpass": view_highpass,
    # Added from literature entries the collector wrote. Each names the entry it
    # came from, so a gain can be traced back to a claim and that claim promoted
    # from `claimed` to `verified` — or refuted.
    "npr": view_npr,
    "median_res": view_median_res,
    "dct_log": view_dct_log,
}

# Views that change how the crop is taken rather than what is done to it, so
# they are applied in the dataset instead of on the batch.
CROP_VIEWS = {
    # Downsample the whole image 2x, then take the same 224 crop. Gives a
    # program a second scale to compare against, which is the only handle it
    # has on the measured scale gap.
    "scale_half": 2,
}

# Views that resize the short side to a fixed length before cropping, so every
# image contributes the same field of view instead of the same pixel count.
#
# The native-crop policy takes 224 pixels wherever they land, which means a 224
# crop of a 6000x4000 camera photo shows 0.2% of the scene while a 224 crop of a
# 1024x1024 generated image shows 4.8% -- a 24x difference in what the backbone
# is looking at, correlated with the very property that separates this dev set at
# AUROC 0.99 on dimensions alone. The frozen backbone is also a semantic model
# fed a texture patch, which is out of the distribution it was trained on, and
# the measured hint is already in the archive: `scale_half`, which is just a 2x
# wider field of view, is the best single view on dev (0.9687 against raw's
# 0.9488).
#
# The counter-argument is not that resizing destroys high-frequency traces --
# this backbone cannot read them anyway (`dct_log` is at chance cross-source) --
# it is that the resize factor is a monotone function of the original size, so
# the scale shortcut may survive as a resampling signature rather than
# disappear. That is why this is measured with the size null beside it rather
# than adopted on the argument.
#
# Validity is deliberately unchanged: an image still needs a short side of at
# least `crop`, so no image is upscaled and the row set is identical to raw's.
# A view that kept more rows would be compared on a different population.
RESIZE_VIEWS = {
    "resize224": 224,
}

ALL_VIEWS = tuple(GPU_VIEWS) + tuple(CROP_VIEWS) + tuple(RESIZE_VIEWS)


@dataclass
class Backbone:
    """A frozen encoder, plus optionally a way to take its patch tokens.

    ``patch_forward`` exists because of what the literature does with adapted
    backbones. Of the 123 knowledge entries that use LoRA or an adapter, **48
    read spatial structure** -- patch tokens, local features, region features --
    which is the single largest group and larger than the 44 that use a
    contrastive objective. A pooled vector cannot express any of them, so
    without this the largest family in the corpus is not reachable from a T2
    program at all.

    It is ``None`` rather than absent on backbones that do not provide it, so a
    caller tests for None instead of guessing by attribute name. Both fallbacks
    here are aggregate-only, and neither is used in a T2 run today.
    """

    name: str
    forward: Callable[[torch.Tensor], torch.Tensor]
    dim: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    #: (B, 3, H, W) -> (B, N, D) patch tokens, or None if unavailable. Under
    #: autocast it returns whatever the backbone returns; callers cast.
    patch_forward: Callable[[torch.Tensor], torch.Tensor] | None = None


def load_backbone(name: str, device: str = "cuda") -> Backbone:
    """Load one frozen backbone in eval mode. All weights come from local disk."""
    if name == "clip_l14":
        import clip

        model, _ = clip.load(os.environ["CLIP_VIT_L14"], device=device)
        visual = model.visual.eval().requires_grad_(False)

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return visual(x.half()).float()

        return Backbone("clip_l14", fwd, 768, CLIP_MEAN, CLIP_STD)

    if name == "dinov2_l14":
        model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vitl14", source="github", pretrained=True
        )
        model = model.to(device).eval().requires_grad_(False)

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return model(x)

        return Backbone("dinov2_l14", fwd, 1024, IMAGENET_MEAN, IMAGENET_STD)

    if name == "dinov3_h16":
        from transformers import AutoModel

        model = AutoModel.from_pretrained(os.environ["DINOV3_HUGE"])
        model = model.to(device).eval().requires_grad_(False)

        # The prefix before the patch tokens: CLS plus whatever register tokens
        # this checkpoint carries. DINOv3 introduced registers and their count is
        # a config field, not a constant -- slicing at 1 on a model that has four
        # returns the first three registers as if they were image patches, and
        # the resulting features look plausible enough that nothing downstream
        # would complain.
        n_prefix = 1 + int(getattr(model.config, "num_register_tokens", 0) or 0)

        def fwd(x: torch.Tensor) -> torch.Tensor:
            out = model(pixel_values=x)
            return out.pooler_output if out.pooler_output is not None \
                else out.last_hidden_state[:, 0]

        def fwd_patch(x: torch.Tensor) -> torch.Tensor:
            # A second full forward, not a cache of the first: the two are never
            # needed in the same call, and holding both graphs at once would
            # double the activation memory through the whole network.
            return model(pixel_values=x).last_hidden_state[:, n_prefix:, :]

        return Backbone("dinov3_h16", fwd, 1280, IMAGENET_MEAN, IMAGENET_STD,
                        patch_forward=fwd_patch)

    raise ValueError(f"unknown backbone: {name}")


class CSVEvalSet(Dataset):
    """Centre crop at native scale from a UFBench-style CSV manifest.

    The cross-source evaluation sets ship as extracted files plus a CSV, not as
    MDS shards, so they need their own reader. Everything downstream is shared:
    same crop policy, same view transforms, same normalisation, so a program
    sees a cross-source image exactly as it sees an in-distribution one.
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        root: str,
        crop: int = CROP,
        variant: str = "native",
        downscale: int = 1,
        resize_short: int = 0,
    ):
        self.rows = rows.reset_index(drop=True)
        self.root = root
        self.crop = crop
        self.recode_spec = RECODE_VARIANTS[variant]
        self.downscale = downscale
        self.resize_short = resize_short

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows.iloc[i]
        blank = torch.zeros(3, self.crop, self.crop)
        try:
            im = Image.open(os.path.join(self.root, row["image_path"])).convert("RGB")
        except Exception:
            return blank, int(row["label"]), 0

        w, h = im.size
        if min(w, h) < self.crop * self.downscale:
            return blank, int(row["label"]), 0
        try:
            im = recode(im, self.recode_spec)
            if self.downscale > 1:
                im = im.resize(
                    (max(1, w // self.downscale), max(1, h // self.downscale)),
                    Image.BICUBIC,
                )
                w, h = im.size
            if self.resize_short and min(w, h) != self.resize_short:
                s = self.resize_short / min(w, h)
                im = im.resize((max(self.resize_short, round(w * s)),
                                max(self.resize_short, round(h * s))),
                               Image.BICUBIC)
                w, h = im.size
        except Exception:
            return blank, int(row["label"]), 0

        left, top = (w - self.crop) // 2, (h - self.crop) // 2
        x = torch.from_numpy(
            np.asarray(
                im.crop((left, top, left + self.crop, top + self.crop)), dtype=np.uint8
            ).copy()
        )
        return x.permute(2, 0, 1).float().div_(255.0), int(row["label"]), 1


@torch.no_grad()
def extract_csv(
    rows: pd.DataFrame,
    root: str,
    backbone: Backbone,
    view: str = "raw",
    batch_size: int = 128,
    workers: int = 12,
    device: str = "cuda",
    crop: int = CROP,
    variant: str = "native",
) -> dict[str, np.ndarray]:
    """Same contract as ``extract``, for CSV-manifest evaluation sets.

    ``generator`` comes from the CSV's ``group`` column, which for these sets is
    either ``<generator>/<label>`` or a bare generator name. It is kept because
    grouped resampling in the gate needs it, and because per-generator scores are
    the only way to see which families a program actually fails on.
    """
    if view not in ALL_VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {ALL_VIEWS}")

    ordered = rows.sort_values("image_path").reset_index(drop=True)
    ds = CSVEvalSet(
        ordered, root, crop=crop, variant=variant,
        downscale=CROP_VIEWS.get(view, 1),
        resize_short=RESIZE_VIEWS.get(view, 0),
    )
    dl = DataLoader(ds, batch_size=batch_size, num_workers=workers,
                    pin_memory=True, shuffle=False,
                    prefetch_factor=4 if workers else None)

    gpu_view = GPU_VIEWS.get(view, lambda t: t)
    mean = torch.tensor(backbone.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(backbone.std, device=device).view(1, 3, 1, 1)

    feats, labels, ok = [], [], []
    n, t0 = 0, time.time()
    for x, y, valid in dl:
        f = backbone.forward((gpu_view(x.to(device, non_blocking=True)) - mean) / std)
        feats.append(f.float().cpu().numpy())
        labels.append(y.numpy())
        ok.append(valid.numpy())
        n += len(y)
    print(f"  done {n} in {time.time() - t0:.1f}s = {n / (time.time() - t0):.0f} img/s",
          flush=True)

    group = ordered["group"].astype(str).to_numpy(dtype=object)
    generator = np.array([g.split("/")[0] for g in group], dtype=object)
    sizes = [_probe_size(os.path.join(root, p)) for p in ordered["image_path"]]
    return {
        "F": np.concatenate(feats),
        "y": np.concatenate(labels),
        "ok": np.concatenate(ok).astype(bool),
        "leaf": group,
        "generator": generator,
        "fmt": np.array([s[0] for s in sizes], dtype=object),
        "width": np.array([s[1] for s in sizes]),
        "height": np.array([s[2] for s in sizes]),
    }


def _probe_size(path: str) -> tuple[str, int, int]:
    try:
        im = Image.open(path)
        return (im.format or "NA"), im.width, im.height
    except Exception:
        return "ERR", 0, 0


class NativeCropSet(Dataset):
    """Centre crop at native scale from MDS-backed images.

    Returns the crop in [0,1] and unnormalised. Normalisation is deferred to the
    GPU so that pixel-level views (VAE round-trip, high-pass) operate on real
    pixel values rather than on a backbone's normalised space.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        crop: int = CROP,
        root: str = MDS_AIGI_ROOT,
        variant: str = "native",
        downscale: int = 1,
        resize_short: int = 0,
    ):
        self.rows = manifest.reset_index(drop=True)
        self.crop = crop
        self.root = root
        self.variant = variant
        self.recode_spec = RECODE_VARIANTS[variant]
        self.downscale = downscale
        self.resize_short = resize_short
        self._cache: dict[tuple[str, int], ShardReader] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _reader(self, leaf: str, shard: int) -> ShardReader:
        key = (leaf, shard)
        if key not in self._cache:
            for r in self._cache.values():
                r.close()
            self._cache.clear()
            path = os.path.join(self.root, leaf)
            self._cache[key] = ShardReader(path, load_index(path)["shards"][shard])
        return self._cache[key]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows.iloc[i]
        blank = torch.zeros(3, self.crop, self.crop)
        try:
            # Two addressing schemes. The training pool is MDS shards reached by
            # (leaf, shard, idx); the evaluation benchmarks are loose files
            # carrying an absolute `path` and no leaf at all.
            #
            # Reading only the first is why every held-out re-extraction on an
            # adapted backbone came back empty: `row["leaf"]` raised KeyError
            # for all 40,285 L3 rows, each one fell into this except block and
            # returned ok=0, and `extract_with` built a bundle of zero rows.
            # Nothing raised. The empty bundle scored nan, `xdev_joint`
            # averaged an empty list to nan, and four arms reported OK after 37
            # minutes each with the one number promotion depends on unusable.
            # A non-empty `path` wins: public datasets are folders of files
            # whose `leaf` is still the real-image group key, not an MDS leaf.
            if not (isinstance(row.get("path"), str) and row.get("path")) and \
                    "leaf" in row.index and isinstance(row.get("leaf"), str):
                rec = self._reader(row["leaf"], int(row["shard"])).sample(int(row["idx"]))
                im = Image.open(io.BytesIO(rec["image"])).convert("RGB")
            else:
                p = str(row["path"])
                if not os.path.isabs(p):
                    p = os.path.join(self.root, p)
                im = Image.open(p).convert("RGB")
        except Exception:
            return blank, int(row["label"]), 0

        w, h = im.size
        # The threshold scales with the view: a half-scale view needs 2x the
        # native short side to still yield a full crop. So views do NOT share a
        # validity mask — scale_half drops strictly more rows than raw. Row
        # *order* is identical across views, so the masks are intersected at
        # load time rather than assumed equal.
        if min(w, h) < self.crop * self.downscale:
            return blank, int(row["label"]), 0

        try:
            im = recode(im, self.recode_spec)
            if self.downscale > 1:
                im = im.resize(
                    (max(1, w // self.downscale), max(1, h // self.downscale)),
                    Image.BICUBIC,
                )
                w, h = im.size
            if self.resize_short and min(w, h) != self.resize_short:
                s = self.resize_short / min(w, h)
                im = im.resize((max(self.resize_short, round(w * s)),
                                max(self.resize_short, round(h * s))),
                               Image.BICUBIC)
                w, h = im.size
        except Exception:
            return blank, int(row["label"]), 0

        left, top = (w - self.crop) // 2, (h - self.crop) // 2
        im = im.crop((left, top, left + self.crop, top + self.crop))

        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy())
        return x.permute(2, 0, 1).float().div_(255.0), int(row["label"]), 1


@torch.no_grad()
def extract(
    manifest: pd.DataFrame,
    backbone: Backbone,
    view: str = "raw",
    batch_size: int = 256,
    workers: int = 24,
    device: str = "cuda",
    crop: int = CROP,
    variant: str = "native",
) -> dict[str, np.ndarray]:
    """Run a manifest through one view of one frozen backbone.

    ``view`` selects the pixel transform; ``variant`` selects the lossy
    re-encode applied before cropping. Row *order* is identical across every
    combination, so caches line up elementwise — but the validity masks are not
    identical, because a half-scale view needs twice the native short side.
    Combine views by intersecting their ``ok`` masks, never by assuming equality.
    """
    if view not in ALL_VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {ALL_VIEWS}")

    ordered = manifest.sort_values(["leaf", "shard", "idx"]).reset_index(drop=True)
    ds = NativeCropSet(
        ordered,
        crop=crop,
        variant=variant,
        downscale=CROP_VIEWS.get(view, 1),
        resize_short=RESIZE_VIEWS.get(view, 0),
    )
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=True,
        shuffle=False,
        prefetch_factor=4 if workers else None,
    )

    gpu_view = GPU_VIEWS.get(view, lambda t: t)
    mean = torch.tensor(backbone.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(backbone.std, device=device).view(1, 3, 1, 1)

    feats, labels, ok = [], [], []
    n, t0 = 0, time.time()
    for x, y, valid in dl:
        x = x.to(device, non_blocking=True)
        x = gpu_view(x)
        f = backbone.forward((x - mean) / std)
        feats.append(f.float().cpu().numpy())
        labels.append(y.numpy())
        ok.append(valid.numpy())
        n += len(y)
        if n % (batch_size * 20) < batch_size:
            print(f"  {n}/{len(ds)} {n / (time.time() - t0):.0f} img/s", flush=True)

    dt = time.time() - t0
    print(f"  done {n} in {dt:.1f}s = {n / dt:.0f} img/s", flush=True)

    return {
        "F": np.concatenate(feats),
        "y": np.concatenate(labels),
        "ok": np.concatenate(ok).astype(bool),
        "leaf": ordered["leaf"].to_numpy(dtype=object),
        "generator": ordered["generator"].to_numpy(dtype=object),
        "fmt": ordered["fmt"].to_numpy(dtype=object),
        "width": ordered["width"].to_numpy(),
        "height": ordered["height"].to_numpy(),
    }
