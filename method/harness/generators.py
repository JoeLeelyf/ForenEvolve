"""Pseudo-fake generators: build fakes from real images alone.

The pairwise-alignment family (82 knowledge entries) rests on one idea — that a
convincing fake can be *made from a real image*, so the pair differs only by the
generative round-trip and every nuisance variable (content, container, scale,
capture device) is held fixed by construction. DDA does exactly this: a real
goes through a VAE, the output is re-compressed at that real's own JPEG quality,
and the two are shown to the model as a pair.

That means the family needs **no external fake dataset**, which is why these are
harness services rather than data to be downloaded.

Two tiers, split by what they cost:

  **A — signal processing, no model.** Milliseconds per image, no weights. These
  cover most of the pseudo-fake literature: an upsampling simulator reproduces
  the transposed-convolution checkerboard that GANs leave, without a GAN
  (`autogan-identity-upsampling-simulator` calls it a "fake-free pseudo-fake
  artifact source"); self-blending, pixel and frequency mixing, and low-pass
  splicing are all pure array work.

  **B — VAE round-trip.** One SD 2.1 autoencoder pass, ~14 img/s. This is DDA's
  and AlignedForensics' actual operator. The knowledge base records the
  reconstructor as a *strength dial* running from VAE-only to full diffusion
  (`diffrec-reconstructor-strength-dial-three-residuals`), so VAE-only is a
  documented operating point rather than a compromise.

Full-diffusion resynthesis (SDIE null-mask inpainting, DIRE inversion) is tier C
and is deliberately absent: the weights are not on this machine, and at DRCT's
recipe of 50 steps it is ~50x the VAE cost, which the 4,000-image quota cannot
absorb.

**Cost weighting matters more than the quota alone.** A VAE image counts four
times a signal-processing one, so a candidate that wants the expensive operator
gets a quarter of the samples. The budget's shape, not the prompt, is what
steers the choice.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

#: Quota units charged per image, by method. Tier A is the unit; the VAE costs
#: four because it is roughly that much slower and because an unweighted quota
#: would make the expensive operator the default.
COST_UNITS = {
    "upsample_sim": 1,
    "resample_residual": 1,
    "self_blend": 1,
    "pixel_mix": 1,
    "freq_mix": 1,
    "lowpass_splice": 1,
    "double_jpeg": 1,
    "vae": 4,
}

RESAMPLE = {
    "nearest": Image.NEAREST, "bilinear": Image.BILINEAR,
    "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS,
    "box": Image.BOX, "hamming": Image.HAMMING,
}


# ── tier A ──────────────────────────────────────────────────────────────────

def upsample_sim(im: Image.Image, rng, factor: int = 2,
                 kernel: str = "nearest") -> Image.Image:
    """Down-then-up resample, leaving the periodic trace an upsampler leaves.

    The artefact NPR reads and that transposed-convolution decoders produce.
    `autogan-identity-upsampling-simulator` records that the artefact can be
    manufactured without training a GAN at all — the upsampling stage is the
    component that produces it, so replaying the stage is enough.
    """
    w, h = im.size
    small = im.resize((max(1, w // factor), max(1, h // factor)),
                      RESAMPLE[kernel])
    return small.resize((w, h), RESAMPLE[kernel])


def resample_residual(im: Image.Image, rng, strength: float = 1.0) -> Image.Image:
    """Add back an amplified resampling residual.

    `bian-resampling-residual-pseudofake-injection`: the difference between an
    image and its resampled self is a resampling fingerprint, and adding it back
    injects that fingerprint without changing content.
    """
    scale = float(rng.uniform(0.5, 0.9))
    w, h = im.size
    small = im.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                      Image.BICUBIC)
    back = small.resize((w, h), Image.BICUBIC)
    a = np.asarray(im, dtype=np.float32)
    r = a - np.asarray(back, dtype=np.float32)
    return Image.fromarray(np.clip(a + strength * r, 0, 255).astype(np.uint8))


def self_blend(im: Image.Image, rng) -> Image.Image:
    """Blend an image with a mildly warped copy of itself inside a soft mask.

    The self-blending pseudo-fake (`fia-usa-selfblend-pseudo-fake-pairs`): a
    boundary artefact is produced with no second image, so content, capture
    device and container are identical on both sides of the pair.
    """
    a = np.asarray(im, dtype=np.float32)
    h, w = a.shape[:2]
    shift = int(rng.integers(1, max(2, min(h, w) // 64)))
    warped = np.roll(np.roll(a, shift, axis=0), shift, axis=1)
    ch, cw = int(h * rng.uniform(0.2, 0.5)), int(w * rng.uniform(0.2, 0.5))
    top, left = int(rng.integers(0, max(1, h - ch))), int(rng.integers(0, max(1, w - cw)))
    mask = np.zeros((h, w, 1), dtype=np.float32)
    mask[top:top + ch, left:left + cw] = 1.0
    # Feathered with a box blur; a hard edge would be a different artefact (a
    # splice line) from the one this is meant to produce. Done as an integral
    # image, which needs the zero row and column prepended — without them the
    # window sums come out one pixel short in each axis.
    k = max(3, (min(ch, cw) // 8) | 1)
    pad = k // 2
    m = np.pad(mask[..., 0], pad, mode="edge")
    cs = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    mask = (box / (k * k))[:h, :w, None]
    out = a * (1 - mask) + warped * mask
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def pixel_mix(im: Image.Image, other: Image.Image, rng,
              ratios=(0.0, 1.0), kernel: str = "lanczos") -> Image.Image:
    """DDA's pixel blend, transcribed from its `custom_transforms.pixel_blend_mix`.

    The partner is resized to the base's size first, then a single blend factor
    is drawn per image — not per pixel — so the result is a convex combination
    of two whole images.
    """
    if other.size != im.size:
        other = other.resize(im.size, RESAMPLE[kernel])
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    b = np.asarray(other.convert("RGB"), dtype=np.float32)
    f = float(rng.uniform(*ratios))
    return Image.fromarray(np.clip(f * b + (1 - f) * a, 0, 255).astype(np.uint8))


def freq_mix(im: Image.Image, other: Image.Image, rng,
             ratios=(0.0, 1.0), patch: int = 8) -> Image.Image:
    """DDA's block-DCT blend, following `custom_transforms.freq_blend_mix`.

    Mixing happens in the DCT domain over `patch`-sized blocks, so the two
    images are combined band by band rather than pixel by pixel — which is what
    makes it a *different* augmentation from `pixel_mix` rather than a variant.
    """
    if other.size != im.size:
        other = other.resize(im.size, Image.LANCZOS)
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    b = np.asarray(other.convert("RGB"), dtype=np.float32)
    h, w = a.shape[:2]
    ph = (h // patch) * patch
    pw = (w // patch) * patch
    f = float(rng.uniform(*ratios))
    out = a.copy()
    if ph and pw:
        def blocks(x):
            return (x[:ph, :pw]
                    .reshape(ph // patch, patch, pw // patch, patch, 3)
                    .transpose(0, 2, 1, 3, 4))
        fa = np.fft.rfft2(blocks(a), axes=(2, 3))
        fb = np.fft.rfft2(blocks(b), axes=(2, 3))
        mixed = np.fft.irfft2(f * fb + (1 - f) * fa, s=(patch, patch), axes=(2, 3))
        out[:ph, :pw] = (mixed.transpose(0, 2, 1, 3, 4)
                         .reshape(ph, pw, 3))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def lowpass_splice(im: Image.Image, other: Image.Image, rng,
                   cutoff: float = 0.25) -> Image.Image:
    """Keep one image's low frequencies and another's high ones.

    `fqa-freda-lowpass-splice`. Isolates the question of *which band* carries
    the forensic evidence: if a detector still fires on a splice whose content
    (low band) is real, it is reading the high band.
    """
    if other.size != im.size:
        other = other.resize(im.size, Image.LANCZOS)
    a = np.fft.fftshift(np.fft.fft2(
        np.asarray(im.convert("RGB"), dtype=np.float32), axes=(0, 1)), axes=(0, 1))
    b = np.fft.fftshift(np.fft.fft2(
        np.asarray(other.convert("RGB"), dtype=np.float32), axes=(0, 1)), axes=(0, 1))
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
    low = (r <= cutoff)[..., None]
    out = np.fft.ifft2(np.fft.ifftshift(np.where(low, a, b), axes=(0, 1)),
                       axes=(0, 1)).real
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def double_jpeg(im: Image.Image, rng) -> Image.Image:
    """Two JPEG passes at different qualities, leaving double-encode residue."""
    out = im
    for q in (int(rng.integers(70, 96)), int(rng.integers(55, 90))):
        buf = io.BytesIO()
        out.convert("RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


# ── tier B ──────────────────────────────────────────────────────────────────

def vae_roundtrip(im: Image.Image, rng, device: str | None = None) -> Image.Image:
    """Encode and decode through the SD 2.1 autoencoder.

    DDA's and AlignedForensics' pseudo-fake operator. The dimensions are cropped
    to a multiple of 8 first, exactly as `Dual-Data-Alignment/Reconstruction/
    vae_rec.py` does — the autoencoder's stride makes that mandatory, and
    resizing instead would add a resampling trace on top of the one being
    measured.
    """
    import torch

    from harness.features import _vae
    from harness.torch_heads import pick_device

    dev = device or pick_device()
    vae = _vae(dev)
    w, h = im.size
    nw, nh = (w // 8) * 8, (h // 8) * 8
    if (nw, nh) != (w, h):
        im = im.crop(((w - nw) // 2, (h - nh) // 2,
                      (w - nw) // 2 + nw, (h - nh) // 2 + nh))
    x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(dev, dtype=next(vae.parameters()).dtype)
    with torch.no_grad():
        lat = vae.encode(2.0 * x - 1.0).latent_dist.sample()
        rec = vae.decode(lat).sample
    rec = ((rec.clamp(-1, 1) + 1.0) / 2.0)[0].permute(1, 2, 0).float().cpu().numpy()
    return Image.fromarray(np.clip(rec * 255.0, 0, 255).astype(np.uint8))


UNARY = {
    "upsample_sim": upsample_sim,
    "resample_residual": resample_residual,
    "self_blend": self_blend,
    "double_jpeg": double_jpeg,
    "vae": vae_roundtrip,
}
BINARY = {
    "pixel_mix": pixel_mix,
    "freq_mix": freq_mix,
    "lowpass_splice": lowpass_splice,
}
METHODS = tuple(UNARY) + tuple(BINARY)


def synthesise_one(im: Image.Image, method: str, rng,
                   partner: Image.Image | None = None) -> Image.Image:
    """Apply one generator. Binary methods fall back to a warped self."""
    if method in UNARY:
        return UNARY[method](im, rng)
    if method not in BINARY:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    if partner is None:
        # No partner supplied: use a resampled copy of the image itself, which
        # keeps the "fake built from a real" property that makes the pair
        # nuisance-free. Mixing against another real would reintroduce a content
        # difference between the two sides.
        partner = upsample_sim(im, rng)
    return BINARY[method](im, partner, rng)
