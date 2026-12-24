"""Build one manifest per full benchmark under the benchmark root (AIGI_EVAL_ROOT).

    source env.sh && "$PY" scripts/build_eval_manifests.py

Every benchmark ships its own directory convention, and the label lives in the
path rather than in a file — so the mapping has to be written out per benchmark
and checked, because getting one of them inverted would silently produce a
detector that looks near-perfect or near-chance for a reason that has nothing to
do with the detector.

Two of the eight are parquet rather than files, and two have RAW camera images
with a pre-converted PNG cache sitting next to them. Both are handled here so
the extraction stage sees one uniform manifest schema:

    path        file on disk, or "<parquet>::<row>" for the parquet-backed sets
    label       0 real / 1 fake
    generator   the fake's generator family, or the real source
    benchmark   which set it came from

Manifests are written outside the agent workspace on purpose: these are test
benchmarks, and `proposer/tools.py:_resolve` refuses paths outside the workspace,
so keeping them here is what makes that refusal meaningful.
"""

from __future__ import annotations

import glob
import os

import pandas as pd

EVAL = os.environ.get("AIGI_EVAL_ROOT", "data/aigi")
OUT = os.environ.get("EVAL_OUT", "eval_output/manifests")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif",
           ".JPEG", ".JPG", ".PNG", ".JFIF")  # WildRF ships 262 .jfif


def _files(d: str) -> list[str]:
    out = []
    for root, _dirs, fs in os.walk(d):
        for f in fs:
            if f.endswith(IMG_EXT):
                out.append(os.path.join(root, f))
    return sorted(out)


def _rows(paths, label, gen, bench):
    return [{"path": p, "label": label, "generator": gen, "benchmark": bench}
            for p in paths]


def chameleon() -> list[dict]:
    """test/{0_real,1_fake}. One pooled generator — Chameleon does not label them."""
    b = f"{EVAL}/chameleon/test"
    return (_rows(_files(f"{b}/0_real"), 0, "chameleon_real", "Chameleon")
            + _rows(_files(f"{b}/1_fake"), 1, "chameleon_fake", "Chameleon"))


def aigibench() -> list[dict]:
    """test/{Generator}/{0_real,1_fake}. Reals are per-generator, not shared."""
    out = []
    for g in sorted(os.listdir(f"{EVAL}/aigibench/test")):
        d = f"{EVAL}/aigibench/test/{g}"
        if not os.path.isdir(d):
            continue
        out += _rows(_files(f"{d}/0_real"), 0, f"real:{g}", "AIGIBench")
        out += _rows(_files(f"{d}/1_fake"), 1, g, "AIGIBench")
    return out


def aigi_now() -> list[dict]:
    """{generator}/{pixel,semantic}/{0_real,1_fake}."""
    out = []
    for g in sorted(os.listdir(f"{EVAL}/aigi_now")):
        d = f"{EVAL}/aigi_now/{g}"
        if not os.path.isdir(d) or g.startswith("."):
            continue
        for sub in ("pixel", "semantic"):
            out += _rows(_files(f"{d}/{sub}/0_real"), 0, f"real:{g}/{sub}", "AIGI-Now")
            out += _rows(_files(f"{d}/{sub}/1_fake"), 1, f"{g}/{sub}", "AIGI-Now")
    return out


def genimage() -> list[dict]:
    """{Generator}/imagenet_ai_*/val/{ai,nature} — ai is fake, nature is real."""
    out = []
    for g in sorted(os.listdir(f"{EVAL}/genimage")):
        d = f"{EVAL}/genimage/{g}"
        if not os.path.isdir(d):
            continue
        for val in glob.glob(f"{d}/*/val"):
            out += _rows(_files(f"{val}/nature"), 0, f"real:{g}", "GenImage")
            out += _rows(_files(f"{val}/ai"), 1, g, "GenImage")
    return out


def synthwildx() -> list[dict]:
    """Per-generator fake directories plus one shared `real`."""
    out = _rows(_files(f"{EVAL}/synthwildx/real"), 0, "real:twitter", "SynthWildX")
    for g in ("dalle3", "firefly", "midjourney_v5"):
        out += _rows(_files(f"{EVAL}/synthwildx/{g}"), 1, g, "SynthWildX")
    return out


def synthbuster() -> list[dict]:
    """Fakes under synthbuster/<gen>/; reals are RAISE-1k .NEF.

    The reals are read from `_real_png_cache`, which holds the 1,000 RAW files
    already converted. Decoding NEF needs rawpy and would otherwise be the one
    place this whole eval fails at image 1.
    """
    out = []
    base = f"{EVAL}/synthbuster/synthbuster"
    for g in sorted(os.listdir(base)):
        d = f"{base}/{g}"
        if not os.path.isdir(d) or g == "RAISE-1k":
            continue
        out += _rows(_files(d), 1, g, "Synthbuster")
    cache = f"{EVAL}/synthbuster/_real_png_cache"
    out += _rows(_files(cache), 0, "real:RAISE-1k", "Synthbuster")
    return out


UNPACKED = os.environ.get("EVAL_UNPACKED", "eval_output/unpacked")


def _unpacked(bench: str) -> list[dict]:
    """Read a benchmark that was materialised out of parquet by
    `scripts/unpack_parquet_evals.py` into <bench>/{0_real,1_fake}/<generator>/.

    The parquet files are not read here at all. Reaching row *i* of a parquet
    means materialising its whole image column, and with ten DataLoader workers
    per shard across eight shards that column gets decoded eighty times — a
    four-row smoke test did not finish in ten minutes. Unpacking once and
    treating every benchmark as files is what makes the extraction uniform.
    """
    out = []
    for lab, y in (("0_real", 0), ("1_fake", 1)):
        base = f"{UNPACKED}/{bench}/{lab}"
        if not os.path.isdir(base):
            continue
        for gen in sorted(os.listdir(base)):
            paths = sorted(
                os.path.join(base, gen, f) for f in os.listdir(f"{base}/{gen}")
            )
            out += _rows(paths, y, gen if y else f"real:{gen}", bench)
    return out


def community_forensics() -> list[dict]:
    return _unpacked("CommunityForensics")


def openfake() -> list[dict]:
    return _unpacked("OpenFake")


# ── the five benchmarks that put us on the published comparison table ───────
#
# These live one level up from EVAL, under EVAL_ROOT directly.
# Together with the eight above they cover 10 of the 11 columns in
# `_docs/benchmark_comparison.xlsx`; DRCT-2M is not on this machine at all.

ROOT_EVAL = os.environ.get("EVAL_ROOT", "data")

#: COCO val2017 originals, fetched separately. DDA-COCO and EvalGEN both ship
#: fakes only, and both need these as negatives.
COCO_REAL = os.environ.get("COCO_REAL", "data/coco/val2017")


def _by_label_dirs(root: str, bench: str) -> list[dict]:
    """Every ``0_real``/``1_fake`` directory under ``root``, at any depth.

    Three of these benchmarks are inconsistent with themselves: in
    AIGCDetectionBenchmark, ``sd_xl`` holds ``0_real``/``1_fake`` directly while
    ``progan`` puts twenty object classes in between, and ForenSynths does the
    same for four of its thirteen generators. Walking for the label directory
    rather than assuming a fixed depth is what keeps both shapes in one builder.

    The generator is the *first* path component below ``root``. The components
    after it are object classes (airplane, bicycle, bedroom), not generators,
    and folding them into the generator key would split one generator's images
    into twenty groups — which matters because the cluster bootstrap and the
    stratified subsample both resample by generator.
    """
    out = []
    for cur, dirs, _files_ in os.walk(root):
        for lab, y in (("0_real", 0), ("1_fake", 1)):
            if lab not in dirs:
                continue
            rel = os.path.relpath(cur, root)
            gen = "pooled" if rel == "." else rel.split(os.sep)[0]
            out += _rows(_files(os.path.join(cur, lab)), y,
                         f"real:{gen}" if y == 0 else gen, bench)
    return out


def aigc_detection_benchmark() -> list[dict]:
    """test/<generator>[/<object class>]/{0_real,1_fake}. 17 generators."""
    return _by_label_dirs(
        f"{ROOT_EVAL}/AIGCDetectionBenchmark/AIGCDetectionBenchMark/test",
        "AIGCDetectionBenchmark")


def forensynths() -> list[dict]:
    """CNN_synth_testset/<generator>[/<object class>]/{0_real,1_fake}.

    ``progan_val`` sits beside the test set and is *not* part of it — it is the
    validation split the original CNNDetection work trained against. Including
    it would put training-adjacent images into a test column.
    """
    return _by_label_dirs(f"{ROOT_EVAL}/ForenSynths/CNN_synth_testset",
                          "ForenSynths")


def wildrf() -> list[dict]:
    """test/{facebook,reddit,twitter}/{0_real,1_fake}.

    Only ``test``. ``train`` and ``val`` exist next to it and are what the
    benchmark's own authors fit on. The generator key is the platform, which is
    the point of this set: it keeps each platform's re-compression intact.
    """
    return _by_label_dirs(f"{ROOT_EVAL}/WildRF/test", "WildRF")


def dda_coco() -> list[dict]:
    """<reconstructor>/val2017/ — every image is a COCO val2017 reconstruction.

    This is the reconstruction benchmark: each fake is a COCO image passed
    through one of six autoencoders, so a fake and its source differ only by the
    round trip. That is what makes it the hardest column for a detector reading
    anything other than reconstruction residue.

    **It ships no reals.** All six directories hold reconstructions of the same
    ~4,971 COCO images, and the negatives the published numbers are computed
    against are the COCO originals, which are not part of the download. We fetch
    val2017 separately (`COCO_REAL`) and use it here. Without it this column can
    only report recall, not balanced accuracy.
    """
    base = f"{ROOT_EVAL}/DDA-COCO/DDA-COCO"
    out = _rows(_files(COCO_REAL), 0, "real:coco_val2017", "DDA-COCO")
    for g in sorted(os.listdir(base)):
        if not os.path.isdir(f"{base}/{g}"):
            continue
        out += _rows(_files(f"{base}/{g}"), 1, g, "DDA-COCO")
    return out


def evalgen() -> list[dict]:
    """GenEval-JPEG/<generator>/*.jpg — **fakes only, no reals ship with it**.

    Five generators (Flux, GoT, Infinity, NOVA, OmniGen), 55,298 images, and not
    one real. Left alone the set yields a recall and nothing else: no AUROC, no
    balanced accuracy, because both need negatives.

    We pair it with COCO val2017, the same reals DDA-COCO needs, because GenEval
    prompts are COCO-style ("a photo of a backpack") so the negative side matches
    in content distribution rather than being an arbitrary pool. **This is our
    choice, not the benchmark's**, and it has to be declared wherever the number
    appears — a different real pool would move the balanced accuracy without
    anything about the detector changing. The generator key says so.
    """
    base = f"{ROOT_EVAL}/EvalGEN/GenEval-JPEG"
    out = []
    for g in sorted(os.listdir(base)):
        if os.path.isdir(f"{base}/{g}"):
            out += _rows(_files(f"{base}/{g}"), 1, g, "EvalGEN")
    out += _rows(_files(COCO_REAL), 0, "real:coco_val2017[borrowed]", "EvalGEN")
    return out


def drct_2m() -> list[dict]:
    """DRCT-2M/<generator>/*.jpg plus COCO val2017 reals.

    The 13 generator directories that make up the benchmark carry 4,000 fakes
    each (52,000); the negatives are the same 5,000 COCO val2017 originals the
    DDA-COCO and EvalGEN columns use. Three inpainting directories ship next to
    them in the download (stable-diffusion-2-inpainting, stable-diffusion-
    inpainting, stable-diffusion-xl-1.0-inpainting-0.1) but are not part of the
    benchmark's generator set and are excluded, matching the archived manifest.
    """
    base = f"{ROOT_EVAL}/DRCT-2M"
    out = _rows(_files(COCO_REAL), 0, "real:coco_val2017", "DRCT-2M")
    for g in sorted(os.listdir(base)):
        if not os.path.isdir(f"{base}/{g}") or "inpainting" in g:
            continue
        out += _rows(_files(f"{base}/{g}"), 1, g, "DRCT-2M")
    return out


def realchain() -> list[dict]:
    """RealChain/<generator>/*.jpg (1,000 each, seven generators) plus
    RealChain/Real (7,000 reals). `degradation_chains.json` is metadata, not
    images, and is skipped.
    """
    base = f"{ROOT_EVAL}/RealChain"
    out = _rows(_files(f"{base}/Real"), 0, "real:realchain", "RealChain")
    for g in sorted(os.listdir(base)):
        if not os.path.isdir(f"{base}/{g}") or g == "Real":
            continue
        out += _rows(_files(f"{base}/{g}"), 1, g, "RealChain")
    return out


def dailybench_fake() -> list[dict]:
    """DailyBench/FakeBench/<generator>/{0_real,1_fake}/<shard>/<file>.jpg.

    Each generator ships its own real source alongside its fakes; the generator
    key is the first directory below FakeBench, labels come from 0_real/1_fake
    at any depth underneath.
    """
    return _by_label_dirs(f"{ROOT_EVAL}/DailyBench/FakeBench", "DailyBench-Fake")


BUILDERS = {
    "Chameleon": chameleon,
    "AIGIBench": aigibench,
    "AIGI-Now": aigi_now,
    "GenImage": genimage,
    "SynthWildX": synthwildx,
    "Synthbuster": synthbuster,
    "CommunityForensics": community_forensics,
    "OpenFake": openfake,
    "AIGCDetectionBenchmark": aigc_detection_benchmark,
    "ForenSynths": forensynths,
    "WildRF": wildrf,
    "DDA-COCO": dda_coco,
    "EvalGEN": evalgen,
    "DRCT-2M": drct_2m,
    "RealChain": realchain,
    "DailyBench-Fake": dailybench_fake,
}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="rebuild just these benchmarks")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    total = 0
    print(f"{'benchmark':22s} {'n':>8s} {'real':>7s} {'fake':>7s} {'gens':>5s}")
    for name, fn in BUILDERS.items():
        if args.only and name not in args.only:
            continue
        rows = fn()
        df = pd.DataFrame(rows)
        if df.empty:
            print(f"  {name:20s} EMPTY — check the layout")
            continue
        path = f"{OUT}/{name}.parquet"
        df.to_parquet(path, index=False)
        nr = int((df.label == 0).sum())
        nf = int((df.label == 1).sum())
        ng = df[df.label == 1].generator.nunique()
        total += len(df)
        print(f"{name:22s} {len(df):8d} {nr:7d} {nf:7d} {ng:5d}")
    print(f"\n{total} images across {len(BUILDERS)} benchmarks -> {OUT}")


if __name__ == "__main__":
    main()
