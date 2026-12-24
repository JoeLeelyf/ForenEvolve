"""Building training manifests from the MDS pool, with the format shortcut removed.

Why this file exists: the training pool is contaminated. Measured on 2026-09-10,
JPEG→real holds at 99.7% and PNG→fake at 99.6%, and "is it a PNG" alone scores
88.29% on the pool — essentially tied with a CLIP linear probe at 87.64%. A
detector trained on a naive draw from this pool learns the container, not the
pixels, and the gain evaporates on any format-clean benchmark.

So sampling happens in two passes:

  1. ``scan_pool``  — walk the shards once, record (label, format, generator,
     size) per candidate sample into a parquet table. This is the I/O-bound
     part; do it once.
  2. ``balance``    — draw a stratified subset from that table in memory. Cheap
     and re-runnable, so the balance target can be retuned without rescanning.

``balance`` equalises cells of (label × format), which caps the draw at the
rarest cell. ``format_only_accuracy`` reports what a container-only classifier
would score on the result — that number belongs next to every model result the
harness ever reports.
"""

from __future__ import annotations

import io
import os
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from harness.mds import ShardReader, load_index

Image.MAX_IMAGE_PIXELS = None

MDS_AIGI_ROOT = os.environ.get(
    "MDS_AIGI_ROOT", "data/mds/aigi"
)

# community_forensics is excluded by default: its "generators" are largely
# DreamBooth / textual-inversion / merge variants off HuggingFace, which share a
# bit-identical VAE decoder with their base model. Counting them as distinct
# generators overstates decoder diversity by more than an order of magnitude.
DEFAULT_TRAIN_LEAVES = [f"openfake/train_{i:05d}" for i in range(0, 16)] + [
    "genimage/imagenet_ai_0419_sdv4",
    "genimage/imagenet_ai_0424_wukong",
    "genimage/imagenet_ai_0419_biggan",
    "genimage/imagenet_glide",
    "genimage/imagenet_midjourney",
    "genimage/imagenet_ai_0508_adm",
]


@dataclass(frozen=True)
class SampleRef:
    """Where one sample lives, plus what the scan learned about it."""

    leaf: str
    shard: int
    idx: int
    label: int
    fmt: str
    width: int
    height: int
    generator: str


def _probe(raw: bytes) -> tuple[str, int, int]:
    """Read format and dimensions from the image header without decoding pixels."""
    try:
        im = Image.open(io.BytesIO(raw))
        return (im.format or "NA"), im.width, im.height
    except Exception:
        return "ERR", 0, 0


def scan_pool(
    leaves: Sequence[str] = tuple(DEFAULT_TRAIN_LEAVES),
    per_leaf: int = 6000,
    root: str = MDS_AIGI_ROOT,
    seed: int = 0,
    max_shards_per_leaf: int = 40,
    workers: int = 0,
) -> pd.DataFrame:
    """Sample candidate indices across shards and record their metadata.

    Indices are drawn uniformly across shards but contiguously within a shard:
    the shard files stream from a network filesystem, so locality is worth more
    than a perfectly uniform draw. The bias this introduces is in *which*
    samples get scanned, not in the label/format statistics, because shards are
    not ordered by either.

    ``workers`` > 0 fans the leaves out over a process pool. Each leaf keeps its
    own seed, so a parallel scan and a serial scan return the same rows.
    """
    if workers > 0 and len(leaves) > 1:
        from multiprocessing import Pool

        args = [(rel, per_leaf, root, seed, max_shards_per_leaf) for rel in leaves]
        with Pool(min(workers, len(leaves))) as pool:
            frames = pool.starmap(_scan_leaf, args)
        frames = [f for f in frames if f is not None and not f.empty]
        return (
            pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        )

    frames = [_scan_leaf(rel, per_leaf, root, seed, max_shards_per_leaf) for rel in leaves]
    frames = [f for f in frames if f is not None and not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _scan_leaf(
    rel: str,
    per_leaf: int,
    root: str,
    seed: int,
    max_shards_per_leaf: int,
) -> pd.DataFrame | None:
    """Scan one leaf. Seeded per-leaf so parallel and serial scans agree."""
    rng = random.Random(f"{seed}:{rel}")
    leaf = os.path.join(root, rel)
    try:
        shards = load_index(leaf)["shards"]
    except FileNotFoundError:
        print(f"  skip (no index.json): {rel}", flush=True)
        return None

    n_pick = min(len(shards), max_shards_per_leaf)
    per_shard = max(1, per_leaf // n_pick)
    picked = sorted(rng.sample(range(len(shards)), n_pick))

    rows: list[SampleRef] = []
    for s in picked:
        n_samples = shards[s]["samples"]
        k = min(per_shard, n_samples)
        start = rng.randint(0, max(0, n_samples - k))
        with ShardReader(leaf, shards[s]) as reader:
            for j in range(start, start + k):
                try:
                    rec = reader.sample(j)
                except Exception:
                    continue
                fmt, w, h = _probe(rec["image"])
                rows.append(
                    SampleRef(
                        leaf=rel,
                        shard=s,
                        idx=j,
                        label=int(rec["label"]),
                        fmt=fmt,
                        width=w,
                        height=h,
                        generator=str(rec.get("generator", ""))[:80],
                    )
                )
    print(f"  {rel}: scanned {len(rows)}", flush=True)
    return pd.DataFrame([r.__dict__ for r in rows])


def format_only_accuracy(df: pd.DataFrame) -> dict[str, float]:
    """Score the container-only classifier: predict fake iff the file is not JPEG.

    On the raw pool this lands at 0.872 (measured over 175,436 samples on
    2026-09-11), essentially tied with a CLIP linear probe. Any training draw
    has to drive it to chance before a model result on that draw means anything.
    """
    if df.empty:
        return {"accuracy": float("nan"), "n": 0}
    pred = (df["fmt"] != "JPEG").astype(int)
    acc = float((pred == df["label"]).mean())
    return {"accuracy": acc, "n": int(len(df))}


def shortcut_nulls(df: pd.DataFrame) -> dict[str, float]:
    """Every metadata-only classifier we know leaks, scored on one table.

    These are nulls, not diagnostics: a detector that does not clear them by a
    wide margin has learned acquisition metadata. Three are tracked because the
    pool leaks through all three —

      ``format_auc``     container type. 0.872 accuracy on the raw pool.
      ``pixels_auc``     image area. Reals are camera photos (median 2.37 Mpx,
                         with 4000x6000 the single most common size); fakes are
                         generator-native (median 1.05 Mpx, 45% exactly 1024x1024).
      ``exact_size_auc`` membership in the set of sizes that are fake-dominated
                         in this table. Strictly stronger than area alone, and
                         it is what an unconstrained model would actually find.

    AUCs are reported oriented so that > 0.5 means the shortcut predicts the
    fake label. A value near 0.5 means the shortcut carries no signal.
    """
    from sklearn.metrics import roc_auc_score

    out: dict[str, float] = {"n": float(len(df))}
    if df.empty or df["label"].nunique() < 2:
        return out | {"format_auc": float("nan"), "pixels_auc": float("nan"),
                      "exact_size_auc": float("nan")}

    y = df["label"].to_numpy()
    out["format_auc"] = float(roc_auc_score(y, (df["fmt"] != "JPEG").astype(int)))

    px = (df["width"] * df["height"]).to_numpy()
    # Smaller area predicts fake, so negate to keep the ">0.5 means leak"
    # convention shared with the other two.
    out["pixels_auc"] = float(roc_auc_score(y, -px))

    # Fake-rate per exact (width, height), applied back as a score. This is
    # fit and scored on the same table on purpose: it is an upper bound on what
    # size alone can buy, which is what a null should report.
    rate = df.groupby(["width", "height"])["label"].transform("mean")
    out["exact_size_auc"] = float(roc_auc_score(y, rate.to_numpy()))
    return out


def cell_counts(df: pd.DataFrame) -> pd.DataFrame:
    """(label × format) contingency table — the thing that has to be flattened."""
    return (
        df.groupby(["label", "fmt"]).size().unstack(fill_value=0).sort_index(axis=1)
    )


def single_format_draw(
    df: pd.DataFrame,
    fmt: str = "JPEG",
    sources: Sequence[str] = ("openfake",),
    per_class: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Balanced draw holding the container format constant.

    This is the default training draw, and it exists because the alternative
    does not scale. Equalising the (label × format) cells caps at the rarest
    cell, and PNG-real is 371 samples out of 175,436 — a 1,484-sample training
    set. Fixing the format instead removes the container channel entirely
    (a constant feature has no signal) and yields 43,722 samples.

    ``sources`` restricts to leaf prefixes that supply *both* labels. genimage
    is excluded by default for exactly this reason: it contributes 24,010
    JPEG reals and zero JPEG fakes, so including it would make "came from
    genimage" a perfect real-label predictor — trading the format shortcut for
    a source shortcut.

    What this draw does *not* fix is resolution; see ``shortcut_nulls``.
    Programs are free to define their own draw, but whatever they pick gets its
    nulls reported next to its score.
    """
    src = df["leaf"].str.split("/").str[0]
    sub = df[(df["fmt"] == fmt) & src.isin(list(sources))]

    counts = sub.groupby("label").size()
    if len(counts) < 2:
        raise ValueError(f"need both labels, got {counts.to_dict()}")

    smallest = int(counts.min())
    if per_class is None:
        per_class = smallest
    elif per_class > smallest:
        raise ValueError(
            f"per_class={per_class} exceeds the smaller class ({smallest}); "
            "sampling with replacement would distort the draw"
        )

    rng = np.random.default_rng(seed)
    parts = [
        sub[sub["label"] == lab].sample(
            n=per_class, random_state=int(rng.integers(1 << 31))
        )
        for lab in sorted(sub["label"].unique())
    ]
    return (
        pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    )


def size_matched_draw(
    df: pd.DataFrame,
    n_bins: int = 8,
    seed: int = 0,
) -> pd.DataFrame:
    """Equalise the min-side distribution across labels, log-binned.

    This is a *control*, not the default draw, and it is important to be precise
    about what it does and does not buy.

    What it fixes: the marginal scale gap. Reals in this pool run from 38 to
    8000 px on the short side (median 1242); fakes are clamped to generator
    buckets (median 1024, 95th percentile 1024). Matching that marginal takes
    the min-side-only AUC from ~0.72 down to ~0.64.

    What it does not fix: the joint (width, height) distribution. Fakes use
    diffusion aspect buckets (1024x1024, 512x512, 832x1216) while reals use
    camera ratios (4000x6000, 3024x4032), so exact-size AUC stays at ~0.996
    even after matching. Matching on the exact pair instead would collapse the
    draw to almost nothing, because reals are essentially never exactly
    1024x1024.

    The structural fix is in preprocessing, not sampling: a fixed-size crop
    taken at native scale makes (width, height) unobservable to the model,
    which is why the DDA recipe crops at 336 rather than resizing. Use this
    draw to check that a result survives when the scale marginal is also
    equalised.
    """
    d = df.copy()
    d["minside"] = d[["width", "height"]].min(axis=1)
    d = d[d["minside"] > 0]

    edges = np.unique(
        np.geomspace(max(32, d["minside"].min()), d["minside"].max() + 1, n_bins + 1)
        .astype(int)
    )
    bins = np.digitize(d["minside"], edges)

    rng = np.random.default_rng(seed)
    parts = []
    for k in np.unique(bins):
        g = d[bins == k]
        counts = g["label"].value_counts()
        n = min(counts.get(0, 0), counts.get(1, 0))
        if n == 0:
            continue
        for lab in (0, 1):
            parts.append(
                g[g["label"] == lab].sample(
                    n=n, random_state=int(rng.integers(1 << 31))
                )
            )
    if not parts:
        raise ValueError("no bin contained both labels")
    return (
        pd.concat(parts)
        .drop(columns=["minside"])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def balance(
    df: pd.DataFrame,
    formats: Iterable[str] = ("JPEG", "PNG"),
    per_cell: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Draw an equal number of samples from every (label × format) cell.

    Kept for the ablation that shows why ``single_format_draw`` is the default:
    on this pool the rarest cell caps the result near 1.5k samples. Passing a
    ``per_cell`` larger than the rarest cell raises rather than sampling with
    replacement, since a duplicated rare cell puts the shortcut back in a way
    that is hard to see downstream.
    """
    formats = list(formats)
    sub = df[df["fmt"].isin(formats)]
    counts = sub.groupby(["label", "fmt"]).size()

    cells = [(lab, f) for lab in sorted(sub["label"].unique()) for f in formats]
    missing = [c for c in cells if c not in counts.index]
    if missing:
        raise ValueError(f"empty (label, format) cells, cannot balance: {missing}")

    smallest = int(counts.min())
    if per_cell is None:
        per_cell = smallest
    elif per_cell > smallest:
        raise ValueError(
            f"per_cell={per_cell} exceeds the smallest cell ({smallest}); "
            "sampling with replacement would put the format shortcut back"
        )

    rng = np.random.default_rng(seed)
    parts = [
        sub[(sub["label"] == lab) & (sub["fmt"] == f)].sample(
            n=per_cell, random_state=int(rng.integers(1 << 31))
        )
        for lab, f in cells
    ]
    out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out
