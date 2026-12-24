"""Method schools, and whether this workspace can actually run them.

The knowledge base grew to 394 literature entries filed by *which object they
change* — data, feature, head, loss, inference. That grouping answers "where
would this edit go" but not the two questions a proposer actually has:

  * what does this school believe, and how does it differ from its neighbours?
  * can I build it here at all?

Without the first, an entry reads as the seventeenth implementation detail of
something never introduced. Without the second, 48 entries describe per-patch
selection and retrieval over a patch grid this workspace does not cache, and the
only way to find that out was to read one and work it out — which sessions did,
repeatedly.

Membership is derived, status is derived, prose is curated. That split matters:
a new entry files itself by prefix or tag so the taxonomy does not rot the way a
hand-maintained list would, and ``requires`` is checked against what the
workspace can really do rather than against a note someone wrote once. The gist
is the part no rule can produce, so it is written by hand and kept to a couple
of sentences.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# Capability keys used by ``requires``. Each is answered from the workspace in
# ``capabilities()``, never from a literal here.
#   pooled_features  a frozen backbone pass, already cached            (T0)
#   view:<name>      a specific cached pixel-transform view            (T0)
#   patch_grid       per-patch tokens rather than one pooled vector
#   pixel_access     the program sees images, so it can augment/re-encode (T1)
#   paired_data      real/fake pairs of the same content               (T1)
#   backbone_train   the backbone itself is trainable                  (T2)


@dataclass(frozen=True)
class Family:
    key: str
    school: str
    title: str
    gist: str                                   # what it believes, vs neighbours
    requires: tuple[str, ...] = ()
    prefixes: tuple[str, ...] = ()              # id prefix before the first '-'
    tags: tuple[str, ...] = ()                  # fallback for the long tail
    note: str = ""                              # local finding, if we have one


FAMILIES: tuple[Family, ...] = (
    Family(key="unfiled", school="cross-method", title="Unclassified mechanisms",
           gist="Entries without a named family; inspect requirements individually before applying.",
           requires=(), note="Unclassified does not mean unavailable or ineffective."),
    Family(
        key="paired-alignment",
        school="frequency / low-level",
        title="Pairwise alignment of fake to real",
        gist=(
            "Remove the nuisance variable by construction: compress each fake at "
            "the paired real's own JPEG quality and resize it by the same factor, "
            "so container and scale cannot separate the classes and only "
            "generation traces remain. Differs from the augmentation school in "
            "being *pairwise* — it needs the matching real, not a random draw."
        ),
        requires=("paired_data", "pixel_access"),
        prefixes=("dda", "af", "aligned", "paired", "dcpt", "cdfa"),
        tags=("paired-training", "paired-augmentation", "dda"),
        note="Synthetic pairs are available via synth_plan/pair_id at T1/T2; natural matched pairs are not supplied.",
    ),
    Family(
        key="reconstruction-residual",
        school="reconstruction error",
        title="Autoencoder / diffusion round-trip residual",
        gist=(
            "Pass the image through a generative autoencoder and subtract: a "
            "generated image sits closer to the model's manifold, so it survives "
            "the round-trip with a smaller residual than a camera photo. The "
            "residual is a *view*, not a score, and is fed to the same head as "
            "any other view."
        ),
        requires=("view:vae_rec",),
        prefixes=("sdie", "drct", "recon", "aeroblade", "dire", "lare", "vae"),
        tags=("diffusion-reconstruction", "reconstruction-error", "residual-view",
              "vae-roundtrip", "reconstruction", "reconstruction-view"),
        note=(
            "Implemented and verified here: `vae_rec` is cached and raw - vae_rec "
            "was the single largest honest gain of the run (+0.0089 headline, "
            "+0.0286 overlap bucket). See obs-recon-residual-works. It costs "
            "robustness — the residual moves when the container is re-encoded."
        ),
    ),
    Family(
        key="frequency-lowlevel",
        school="frequency / low-level",
        title="Spectral and resampling fingerprints",
        gist=(
            "Upsampling layers leave periodic structure — checkerboard peaks, a "
            "comb in the spectrum, a predictable cross-kernel residual. Read it "
            "from a high-pass or spectral view rather than from pixels. Unlike "
            "the paired school this needs no pairs, but it is the most fragile "
            "under resize and re-encode."
        ),
        requires=("view:dct_log", "view:npr", "view:highpass"),
        prefixes=("f3net", "dct", "checkerboard", "angular", "comb", "npr",
                  "spectrum", "cross", "block", "lfs", "midhigh"),
        tags=("frequency", "dct", "upsampling", "upsampling-comb", "highpass",
              "frequency-domain", "radial-spectrum", "frequency-augmentation",
              "natural-image-statistics"),
        note="`dct_log`, `npr`, `median_res` and `highpass` are all cached and usable.",
    ),
    Family(
        key="jpeg-compression",
        school="frequency / low-level",
        title="Compression history and quality factor",
        gist=(
            "What the container *used to be* is recoverable: quantisation tables, "
            "double-encode residue, block-grid alignment. Useful as an auxiliary "
            "signal and dangerous as a shortcut — on this data the container "
            "alone separates some benchmarks perfectly."
        ),
        requires=("pixel_access",),
        prefixes=("jpeg", "codec", "qf"),
        tags=("jpeg", "compression"),
        note=(
            "Read obs-format-shortcut-and-robustness before using anything here. "
            "Training format is constant, so format_auc is 0.5 by construction; "
            "the evaluation format gap comes from the re-encodes."
        ),
    ),
    Family(
        key="frozen-vfm-probe",
        school="training-free",
        title="Linear probe on a frozen vision foundation model",
        gist=(
            "Do not train a detector: take a frozen general-purpose backbone and "
            "fit the smallest possible head. The claim is that the separation is "
            "already in the representation. This is the null hypothesis every "
            "other family has to beat."
        ),
        requires=("pooled_features",),
        prefixes=("frozen", "vfm", "clip", "probe", "univfd"),
        tags=("frozen-vfm", "probe", "training-free"),
        note="This is `baseline_linear_probe` — 0.9488 here. The bar, not a proposal.",
    ),
    Family(
        key="patch-memory",
        school="training-free / retrieval",
        title="Per-patch scoring, selection and memory banks",
        gist=(
            "One pooled vector per image throws away where the evidence is. These "
            "methods score patches independently, select the most anomalous, or "
            "retrieve against a bank of stored patch prototypes."
        ),
        requires=("patch_grid",),
        prefixes=("mirror", "tap", "patchhead", "patchcraft", "glass", "spai", "mlep"),
        tags=("patch-aggregation", "patch-selection", "memory-bank",
              "local-aggregation", "patch-shuffling"),
        note=(
            "Inference-time patch memory is unavailable in pooled caches. "
            "Training-time patch objectives ARE available at T2 through "
            "adapt_needs_patch and AdaptBatch.patch; these mechanisms can be adapted."
        ),
    ),
    Family(
        key="supervised-general",
        school="supervised general",
        title="Trained detectors with engineered inputs",
        gist=(
            "Train end-to-end, but feed the network something other than pixels — "
            "selected extreme patches, SVD-residual features, a gated high-frequency "
            "adapter. The engineering is in the input, not the objective."
        ),
        requires=("pixel_access",),
        prefixes=("aide", "safe", "effort", "fatformer", "npr_det"),
        tags=("aigcd",),
        note=(
            "Mostly T1/T2: these assume the network sees images. The parts that "
            "survive at T0 are their head and feature-combination choices."
        ),
    ),
    Family(
        key="augmentation-degradation",
        school="engineering",
        title="Augmentation and degradation schedules",
        gist=(
            "Generalisation is bought with the right corruption distribution: "
            "blur, resize, re-encode, and the dose matters more than the list. "
            "Unlike the paired school these are drawn independently of the real."
        ),
        requires=("pixel_access",),
        prefixes=("bondi", "cutmix", "core", "degradation", "resize", "flex",
                  "fia", "fqa", "srgan", "diffake", "ssafe"),
        tags=("augmentation", "robustness", "resize", "degradation",
              "pseudo-fake", "data-augmentation", "data-curation", "self-blend"),
        note=(
            "Training image operations and synthesis are implemented at T1/T2; "
            "T0 can only change the cached-feature head."
        ),
    ),
    Family(
        key="head-objective",
        school="engineering",
        title="Heads, losses, calibration and pooling",
        gist=(
            "Hold the features fixed and change what sits on top: margins, "
            "contrastive terms, discriminant heads, calibration, rank versus "
            "probability pooling. The only family fully expressible at T0."
        ),
        requires=("pooled_features",),
        prefixes=("gaussian", "lora", "contrastive", "confidence", "vlm", "prototype"),
        tags=("head", "aggregation", "loss", "calibration", "lora",
              "feature-geometry", "feature-refinement"),
        note=(
            "Where most of this run's accepted candidates live, and also where the "
            "label leak appeared — anything fitted per class must be applied "
            "class-agnostically at score time. See "
            "obs-label-leak-via-class-aligned-scaling."
        ),
    ),
    Family(
        key="video-temporal",
        school="video spatiotemporal",
        title="Temporal and motion artifacts in generated video",
        gist=(
            "A generated video is inconsistent across time in ways a single "
            "frame does not show: optical-flow trajectories that violate "
            "physical motion, curvature in the frozen-backbone embedding path, "
            "spatiotemporal gradient statistics. The image families all reduce "
            "to one frame; these are the ones that cannot."
        ),
        requires=("video_frames",),
        prefixes=("demamba", "g2vd", "motionphys", "nsg", "reconfuse", "cmta",
                  "vpvp", "straightening", "dip", "genvideo"),
        tags=("video", "temporal", "optical-flow", "spatiotemporal", "motion",
              "aigv", "frame-sampling"),
        note=(
            "BLOCKED: nothing in this workspace decodes video. The four AIGV "
            "benchmarks are extracted locally as files but no frame reader, no "
            "temporal view and no video backbone exist, so a program cannot see "
            "more than one frame. Collected ahead of that capability because two "
            "of these papers restate, for video, problems already measured here "
            "on images — native-scale processing versus resize, and shortcut "
            "learning from the preprocessing pipeline."
        ),
    ),
    Family(
        key="evaluation-method",
        school="methodology",
        title="Benchmarks, confounds and how to measure",
        gist=(
            "Not detectors: what makes a number mean something. Shortcut nulls, "
            "source isolation, format and resolution confounds, held-out protocol."
        ),
        requires=(),
        prefixes=("eval", "confound", "benchmark", "codec_holdout", "synris"),
        tags=("confound", "generalization", "code-vs-text", "eval", "evaluation",
              "confound-control", "methodology", "measurement", "shortcut"),
        note="Read these before claiming any delta. Cheap, and they invalidate work.",
    ),
)


def capabilities(feats_dir: str = "data/feats", backbone: str = "dinov3_h16") -> dict:
    """What this workspace can actually do, measured rather than declared.

    A family card that says "blocked" has to be right, or it becomes the next
    stale instruction. So every capability is answered from the filesystem and
    the implemented tiers, not from a constant.
    """
    import os
    from harness.session import experiment, CURRENT, ROOT
    exp = experiment()
    if exp:
        from harness.research import ResearchStore
        spec = exp["spec"]
        assignment = (ResearchStore(ROOT).get("assignments", CURRENT.get()) or {}) if CURRENT.get() else {}
        tiers = {assignment["tier"]} if assignment.get("tier") else set(spec["slots"])
        caps = {"pooled_features": True, "patch_grid": False, "video_frames": False}
        caps.update({f"view:{v}": True for v in spec["dataset"]["views"]})
        pixels = bool(tiers & {"T1", "T2"})
        caps.update(pixel_access=pixels and spec["capabilities"]["image_op"],
                    paired_data=pixels and spec["capabilities"]["synth"],
                    training_patch="T2" in tiers, backbone_train="T2" in tiers)
        return caps

    from harness.features import ALL_VIEWS

    ROOT_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

    caps = {"pooled_features": True}
    for v in ALL_VIEWS:
        suffix = "" if v == "raw" else f"__{v}"
        caps[f"view:{v}"] = os.path.exists(
            f"{feats_dir}/split_train__{backbone}{suffix}.npz"
        )
    # The cache stores one pooled vector per image; there is no patch axis.
    caps["patch_grid"] = False
    # Derived from what the inner loop will actually score, not asserted here.
    from harness.inner_loop import IMPLEMENTED_TIERS

    caps["pixel_access"] = bool({"T1", "T2"} & set(IMPLEMENTED_TIERS))
    # Pixels are necessary but not sufficient for the paired school: it also
    # needs real/fake pairs of the same content, and this pool has none. DDA-COCO
    # would supply them; until it is on disk the family stays blocked for a
    # reason that is about data, not about the tier.
    caps["paired_data"] = caps["pixel_access"]
    caps["training_patch"] = "T2" in IMPLEMENTED_TIERS
    caps["backbone_train"] = "T2" in IMPLEMENTED_TIERS
    # No frame reader, no temporal view, no video backbone. The AIGV benchmarks
    # are extracted on disk, but a DetectorProgram sees one cached vector per
    # item, so video is a capability rather than just more data.
    caps["video_frames"] = False
    return caps


def family_of(entry) -> str:
    """Which family an entry belongs to: prefix first, then tags, else unfiled.

    Prefix wins because the named-method families (dda, drct, mirror) are the
    ones whose entries share a prefix by construction. Tags catch the long tail —
    96 prefixes hold only one or two entries each, and filing those by prefix
    would produce a hundred families of size one, which is a list again.
    """
    declared = (getattr(entry, "family", "") or "").strip()
    if declared and get_family(declared) is not None:
        # An entry may name its own school. Inference is a default, not a
        # verdict: tag overlap put obs-recon-residual-works in the paired
        # school because it mentions DDA, and a tie broken by declaration
        # order is not a reason to misfile the run's most valuable entries.
        return declared
    head = entry.id.split("-")[0].lower()
    for f in FAMILIES:
        if head in f.prefixes:
            return f.key
    ent_tags = {t.lower() for t in entry.tags}
    best, best_hits = "", 0
    for f in FAMILIES:
        hits = len(ent_tags & set(f.tags))
        if hits > best_hits:
            best, best_hits = f.key, hits
    return best or "unfiled"


def get_family(key: str) -> Family | None:
    for f in FAMILIES:
        if f.key == key:
            return f
    return None


def status_of(fam: Family, caps: dict | None = None) -> tuple[str, str]:
    """(status, why) for one family, against measured capabilities."""
    caps = caps if caps is not None else capabilities()
    missing = [r for r in fam.requires if not caps.get(r, False)]
    if not missing:
        return "available", ""
    return "blocked", "needs " + ", ".join(missing)
