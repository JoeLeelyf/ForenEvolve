"""The outer loop: baselines, then propose / validate / score / record, forever.

Ported from ``meta-harness/reference_examples/text_classification/meta_harness.py``.
What is kept from that design, and why:

  * ``evolution_summary.jsonl`` with a **pre-registered hypothesis per
    candidate**, so a result can be compared against what was claimed rather
    than narrated after the fact.
  * Import-checking every candidate before it costs anything.
  * A run that has been finalised against the sealed set can never evolve again.
  * Failures are recorded, not skipped. A crashed candidate is feedback.

What is different: the proposer is a local model rather than Claude Code, the
handoff is parsed from the final message rather than a file the proposer writes
(fewer moving parts for a 27B to get wrong), and every candidate is gated by a
cluster-bootstrap paired test instead of a bare score comparison.

    source env.sh && "$PY" meta_harness.py --iterations 5 --run-name r1
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime

from harness.inner_loop import RunRecord, Workspace, run_candidate
from harness.knowledge import family_index as knowledge_index, settle
from proposer.qwen_proposer import QwenProposer, ProposerResult, SessionStats
from proposer.tools import set_session_tag
from harness.process_queue import PROTOCOL, ScoringPool, atomic_json, run_queue
from harness.budget import TIER_WALL_LIMIT

ROOT = os.path.abspath(os.path.dirname(__file__))
SKILL_PATH = os.path.join(ROOT, "proposer", "SKILL.md")
BASELINES = [
    "baseline_linear_probe",     # raw only; the bar
    "baseline_pcdrop_probe",     # recorded negative result, kept so it is not redone
    "baseline_recon_residual",   # raw + vae_rec; currently the frontier
]

_interrupted = False


def _handle_signal(signum, frame):  # noqa: ANN001
    global _interrupted
    _interrupted = True
    print("\nInterrupted; finishing the current step...", flush=True)


def should_stop():
    return _interrupted or os.path.exists(os.path.join(ROOT, "STOP"))


def parse_candidates(text: str) -> list[dict]:
    """Pull the CANDIDATES block out of the proposer's final message.

    Tolerant on purpose: a smaller model will not reproduce a format exactly,
    and losing three prototyped candidates to a stray blank line is a bad
    trade. Anything with a ``name:`` is taken; the rest of the fields default.
    """
    if "CANDIDATES" in text:
        text = text.split("CANDIDATES", 1)[1]
    out: list[dict] = []
    for block in re.split(r"\n\s*---+\s*\n", text):
        fields = dict(
            re.findall(r"^\s*(name|axis|hypothesis|base)\s*:\s*(.+?)\s*$",
                       block, re.MULTILINE | re.IGNORECASE)
        )
        fields = {k.lower(): v for k, v in fields.items()}
        name = fields.get("name", "").strip().strip("`")
        if name and name.isidentifier():
            out.append({
                "name": name,
                "axis": fields.get("axis", "?"),
                "hypothesis": fields.get("hypothesis", ""),
                "base": fields.get("base", ""),
            })
    return out


def load_program(name: str):
    """Import programs/<name>.py and return its PROGRAM class."""
    import importlib

    mod = importlib.import_module(f"programs.{name}")
    importlib.reload(mod)
    cls = getattr(mod, "PROGRAM", None)
    if cls is None:
        raise ImportError(f"programs.{name} does not set PROGRAM")
    return cls


# One lens per parallel session. Running three copies of the same prompt would
# return three near-identical candidates, so diversity is assigned rather than
# hoped for — the same reason Meta-Harness rotates axes across iterations.
def _untested_views(run_dir: str, available: tuple[str, ...]) -> list[str]:
    """Views that exist but no archived candidate has declared.

    The lens text used to name the four views that existed when it was written.
    Three more were added and the instruction kept pointing at the old set, so
    the proposer was told to combine exactly the views it already knew worked.
    Deriving the list from the archive means a newly extracted view announces
    itself.
    """
    used: set[str] = set()
    path = os.path.join(run_dir, "evolution_summary.jsonl")
    if os.path.exists(path):
        for line in open(path):
            try:
                used.update(json.loads(line).get("views") or [])
            except json.JSONDecodeError:
                continue
    return [v for v in available if v not in used]


def _leaking_systems(path: str = "logs/leak_test.json") -> set:
    """Programs shown to read labels at score time, from the permutation audit.

    Kept as a side file rather than folded into the archive because the archive
    is append-only: those rows record what was measured at the time, and that
    record should stay intact even though the numbers turned out to be bought
    with the answer. Marking them at render time shows the truth without
    rewriting the history.
    """
    try:
        with open(path) as f:
            return {r["program"] for r in json.load(f) if r.get("leaks")}
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return set()


def _fail_reason(row: dict) -> str:
    """A compact why for a failed row, for the digest.

    The digest showed `failed` and nothing else. Iterations 62 and 63 produced
    five failures -- two of them the same batch-dependence rejection -- and the
    proposer's next session read five identical `failed` markers with no way to
    learn from any of them. The rejection messages were written to teach the
    next attempt and were never delivered, so the search was free to repeat the
    mistake indefinitely.

    Short on purpose: the full message stays in the archive for `read_file`, and
    the digest's whole reason for existing is that sessions were spending 27% of
    their tool calls paging through rows.
    """
    e = (row.get("error") or "").strip()
    if not e:
        return ""
    first = e.splitlines()[-1]
    for tag, short in (
        ("BATCH DEPENDENCE", "BATCH-DEPENDENT: emits a within-batch rank, not a per-image score"),
        ("LABEL LEAK", "LABEL LEAK: score() read the evaluated set's labels"),
        ("BUDGET", "OVER BUDGET: exceeded the tier wall limit"),
        ("does not set PROGRAM", "NO PROGRAM: module defines no PROGRAM class"),
    ):
        if tag in first:
            return short
    return first[:70]


def archive_digest(run_dir: str, tail: int = 24) -> str:
    """One line per archived candidate, for injection into the task prompt.

    The archive is the only authoritative record of what has been tried, and it
    is also the most expensive thing in the workspace to read: 81 rows average
    2,035 characters each because every row carries its pre-registered
    hypothesis, so ``read_file`` returns about seven rows per call. Sessions
    were spending ten of their fourteen tool calls paging through it — 27% of
    all tool calls across iterations 20–25, and rising, because the cost grows
    with the archive while the turn budget does not.

    Dropping the hypothesis turns the whole history into ~6,000 characters,
    less than a single one of those calls. The hypotheses stay reachable with
    ``read_file`` when a specific row matters; what every session needs first is
    the shape of the search, not the prose.

    Promoted rows are always shown, however old, because the frontier lineage is
    what a new candidate builds on. The rest are capped to the most recent
    ``tail`` so this stays bounded as the run gets longer.
    """
    path = os.path.join(run_dir, "evolution_summary.jsonl")
    if not os.path.exists(path):
        return "(archive is empty)"
    rows = []
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("system"):
            rows.append(r)
    if not rows:
        return "(archive is empty)"

    keep_from = max(0, len(rows) - tail)
    leaking = _leaking_systems()

    # Rows from before the criterion reset are history, not a bar to clear. They
    # were promoted under dev AUROC alone and the lineage they describe is made
    # of within-batch rankers, so their 0.9931 is both unreachable by an honest
    # candidate and the wrong thing to reach for -- a session reading the digest
    # would take it as the standing target and aim straight back at the metric
    # that produced the problem. Full-suite scoring put that frontier last of
    # six at 82.48 balanced accuracy.
    lineage_start = 0
    try:
        with open(os.path.join(run_dir, "frontier.json")) as fh:
            lineage_start = int(json.load(fh).get("lineage_start", 0) or 0)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    out, elided = [], 0
    for i, r in enumerate(rows):
        if i < keep_from and not r.get("promoted"):
            elided += 1
            continue
        if elided:
            out.append(f"  ... {elided} earlier non-promoted rows, in the file")
            elided = 0
        flags = " PROMOTED" if r.get("promoted") else ""
        if r.get("outcome") == "promotion_refused":
            flags = " REFUSED"
        name = str(r.get("system", ""))
        if name in leaking:
            # Loud, and last, so it is the final thing read on the line. These
            # numbers were bought with the labels; they are not a target.
            flags += "  <-- LEAKED, numbers invalid"
        # The first two dozen rows were appended with ``iteration`` still 0, so
        # the field disagrees with the name. The name is the one that was right,
        # and printing a wrong number is worse than printing none.
        m = re.match(r"cand_i(\d+)_", name)
        it = m.group(1) if m else str(r.get("iteration", "?"))
        if lineage_start and m and int(m.group(1)) < lineage_start:
            flags += "  <-- OLD CRITERION (dev AUROC, ranker lineage); not a target"
        if r.get("outcome") == "failed":
            out.append(f"  i{it:<3} {name[:18]:18s} "
                       f"{str(r.get('axis', '?'))[:1]} FAILED -- {_fail_reason(r)}")
            continue
        out.append(
            f"  i{it:<3} {name[:18]:18s} "
            f"{str(r.get('axis', '?'))[:1]} auc={r.get('auc')} ov={r.get('overlap_bucket')} "
            f"xd={r.get('xdev_mean')} fg={r.get('format_gap')} "
            f"{str(r.get('outcome', ''))[:9]}{flags}"
        )
    if elided:
        out.append(f"  ... {elided} earlier non-promoted rows, in the file")
    return "\n".join(out)


LENSES = [
    ("A", "views: which cached views to combine, and how"),
    ("B", "the head: losses, margins, calibration, non-linear or ensembled heads"),
    ("C", "sample weighting: which training rows matter, and how much"),
    ("D", "robustness: optimise the format and scale gaps, not the headline AUROC"),
    ("E", "feature geometry: normalisation, kernels, cross-view alignment "
          "(note: removing dominant directions has failed three times)"),
    ("F", "aggregation: combining several views or heads into one score"),
]


# One line per view, so the prompt can say what each one is without the SKILL
# having to be edited every time a view is added.
VIEW_NOTES = {
    "raw": "224 centre crop at native scale, pooled",
    "vae_rec": "same crop after an SD 2.1 VAE round-trip; raw - vae_rec is the DDA/DIRE residual",
    "highpass": "crop minus its Gaussian blur",
    "scale_half": "crop taken from a 2x-downsampled image; the handle on scale_gap",
    "npr": "raw - up2x_nearest(down0.5x_nearest(raw)); the NPR upsampling-trace residual",
    "median_res": "raw - median_filter(raw, 5x5); isolates periodic grid artefacts without edge energy",
    "dct_log": "per-image standardised log magnitude spectrum",
}


def parse_endpoints(spec: str) -> list[dict]:
    """Turn ``url|key,url|key`` into endpoint dicts.

    The key is optional: an endpoint with no key gets "EMPTY", which is what a
    local vLLM started without --api-key expects. Remote instances need one, and
    getting it wrong returns a bare 401 with no hint about which of several
    endpoints refused, so the index is carried into the error path by the caller.
    """
    out = []
    for chunk in (spec or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        url, _, key = chunk.partition("|")
        out.append({"base_url": url.strip(), "api_key": key.strip() or "EMPTY"})
    return out


def default_endpoints() -> list[dict]:
    """Where to propose when --propose-endpoints is not given."""
    return parse_endpoints(os.environ.get("PROPOSER_ENDPOINTS", "")) or [{
        "base_url": os.environ.get("PROPOSER_BASE_URL", "http://127.0.0.1:8000/v1"),
        "api_key": os.environ.get("PROPOSER_API_KEY", "EMPTY"),
    }]


ENDPOINTS: list[dict] = default_endpoints()


def _held_out_brief(held_out: dict | None, best: dict) -> str:
    """What the proposer is told about the layer it is graded on.

    Limited disclosure, and the limit is the substance. The proposer is given an
    abstract characterisation of the held-out layer and **one scalar** — the
    incumbent's score on it. It is not given set names, generator names, or any
    per-set decomposition, because each of those is a handle for fitting the
    validation layer directly rather than building something that generalises to
    it.

    Saying nothing at all was the alternative and is worse. A search told only
    "maximise dev" optimises three held-out generator families, which is what
    made the frontier sit unmoved for six iterations. Telling it what kind of
    thing it will be measured on, without telling it which things, is what lets
    it aim at breadth. Every disclosure is one scalar per iteration and is
    counted in the archive so the total is auditable.
    """
    if not held_out:
        return ""
    prev = best.get("xdev_joint")
    prev_txt = (f"The current frontier scores **{prev:.3f}** there.\n"
                if isinstance(prev, (int, float)) else
                "Nothing has been scored there yet.\n")
    return (
        "## What you are scored on\n"
        "Your program is evaluated on a held-out set **you cannot read**. It is\n"
        "not in this workspace and every file tool will refuse it. Known about it:\n"
        f"  · {held_out.get('n_sets', '?')} independent collections, "
        f"{held_out.get('n_images', '?')} images, none from the training pool\n"
        "  · generative paradigms: GAN, diffusion, autoregressive, commercial closed models\n"
        "  · release dates spanning 2019 to 2026 — both ends are where detectors fail\n"
        "  · short sides from 256 to 4096, long-tailed\n"
        "  · degradations: JPEG q50–95, WebP, resize, second-pass platform compression\n"
        "  · content from photography, rendering, screenshots and social-media reposts\n\n"
        "**The score is the mean over those collections of "
        "`(AUROC + balanced accuracy) / 2`**, with the decision threshold fitted\n"
        "on training scores and then frozen — so a program whose output only\n"
        "makes sense as a ranking within its batch scores well on the first term\n"
        "and badly on the second. Emit a per-image score.\n\n"
        f"{prev_txt}"
        "Dev is **not** the target any more. It holds three held-out generator\n"
        "families and it saturated; it is now only a floor you must not fall far\n"
        "below. Optimising it further is how the last six iterations produced\n"
        "nothing. Aim at breadth across paradigms and eras instead.\n\n"
        "You cannot see the held-out set, so the way to reach it is to build\n"
        "training data that resembles what you will be tested on. At T1 you can:\n"
        "`synth_plan = [{\"method\": ..., \"n\": ...}]` builds pseudo-fakes from\n"
        "your own training reals. `upsample_sim` manufactures the periodic\n"
        "upsampling trace a GAN decoder leaves **without a GAN**; `vae` is the\n"
        "reconstruction round trip; `double_jpeg`, `resample_residual`,\n"
        "`self_blend`, `pixel_mix`, `freq_mix`, `lowpass_splice` are the rest.\n"
        "Quota is 4,000 weighted units per candidate and `vae` costs 4 each, so\n"
        "the expensive operator buys a quarter of the samples.\n\n"
    )


def render_task(
    iteration: int,
    run_dir: str,
    frontier: dict,
    max_turns: int,
    slot: int,
    axis: str,
    lens: str,
    views: tuple[str, ...] = (),
    untested: list | None = None,
    n_programs: int = 1,
    t1_allowed: bool = False,
    t1_rows: int = 12000,
    t2_allowed: bool = False,
    held_out: dict | None = None,
) -> str:
    best = frontier.get("best", {})
    schools = (["paired-alignment", "patch-memory", "head-objective", "supervised-general", "augmentation-degradation", "unfiled"] if t2_allowed else
               ["paired-alignment", "augmentation-degradation", "jpeg-compression", "supervised-general", "unfiled"] if t1_allowed else
               ["frozen-vfm-probe", "frequency-lowlevel", "reconstruction-residual", "head-objective", "unfiled"])
    school = schools[(iteration + slot) % len(schools)]
    budget = int(max_turns * 0.6)
    names = ", ".join(f"`cand_i{iteration}_s{slot}_{k}`" for k in range(n_programs))
    return (
        f"Run iteration {iteration}, session {slot}.\n\n"
        f"## Your axis this session: {axis} — {lens}\n"
        f"Study `{school}` with open_family and read at least one entry in full. "
        f"Inspect a relevant approved source implementation when one exists; "
        f"record entry IDs and source files in the hypothesis. If its mechanism "
        f"needs an unavailable capability, explain the limitation and use a "
        f"compatible mechanism from the same school.\n"
        + (f"**Untested views: {', '.join(untested)}.** No archived candidate "
           f"has used these. They were added because published methods depend "
           f"on them, so there is no history to lean on — that is the point.\n"
           if untested else "")
        + f"Other sessions are working other axes in parallel. Stay on yours.\n\n"
        + _held_out_brief(held_out, best)
        + f"## Views cached right now\n"
        f"This list is generated from the workspace, not from your instructions,\n"
        f"so it is authoritative. Declare the ones you use in `views`.\n"
        + "".join(f"  {v}: {VIEW_NOTES.get(v, '(no note)')}\n" for v in views)
        + "\n"
        f"## What is already known\n"
        f"The knowledge base, by method school. Open one with `open_family(key)`\n"
        f"for its entries; `read_knowledge(id)` gives one in full. Families\n"
        f"marked BLOCKED are missing a capability this workspace does not have,\n"
        f"so a candidate built from them cannot run.\n"
        f"```\n{knowledge_index()}\n```\n\n"
        f"## Where things stand\n"
        f"Every scored candidate, most recent last. Promoted rows are the\n"
        f"frontier lineage and are always shown. Hypotheses are not here — read\n"
        f"a specific row out of the file when you need one.\n"
        f"```\n{archive_digest(run_dir)}\n```\n"
        f"- Full history with hypotheses: `{run_dir}/evolution_summary.jsonl`\n"
        f"- Current frontier: {json.dumps(best, ensure_ascii=False)}\n\n"
        + ("## This session must use tier T2 — you must adapt the backbone\n"
           "This session is assigned T2. Set `tier = \"T2\"` and declare a\n"
           "`lora_plan`. You may combine head changes, training image operations,\n"
           "synthesis, and adaptation losses in this candidate.\n\n"
           "The backbone is frozen for every other tier. Here you may fit LoRA\n"
           "adapters into it and then have every feature re-extracted through the\n"
           "adapted model, which is the one thing T0 and T1 cannot do at all.\n\n"
           "Declare a plan; the harness prices and caps it before an image is\n"
           "touched, and refuses an over-budget plan rather than clamping it:\n"
           "```python\n"
           "class MyProgram(DetectorProgram):\n"
           "    tier = \"T2\"\n"
           "    lora_plan = {\"r\": 8, \"alpha\": 16, \"targets\": \"attention\",\n"
           "                 \"epochs\": 2, \"lr\": 1e-4, \"rows\": 20000}\n"
           "```\n"
           "`targets` is one of attention / attention-qv / attention-mlp, or an\n"
           "explicit list of module-name suffixes. Ceilings: rank 32, 4 epochs,\n"
           "20,000 rows. Measured cost at the defaults: 5.7 min to adapt, plus\n"
           "~3.6 min per view to re-extract.\n\n"
           "**What the adapters are trained towards is yours to choose.** Override\n"
           "`adapt_loss(batch, head)`; not overriding it means plain BCE on the\n"
           "pooled feature, which is a documented operating point rather than a\n"
           "default to accept without thinking. `batch` carries `pooled` (B,D),\n"
           "`patch` (B,N,D) when you set `adapt_needs_patch = True`, `images`\n"
           "normalised, `y`, `groups` — generator family for fakes, source leaf\n"
           "for reals — and `pair_id`, which is equal for a synthesised\n"
           "pseudo-fake and the real it was built from and -1 elsewhere. `groups`\n"
           "says which family a row belongs to; `pair_id` says which two rows are\n"
           "the same image on either side of an operator.\n\n"
           "Use actual batch.y.shape[0], never the configured batch size: invalid\n"
           "decoded rows are filtered. Prototype custom losses with multiple batch\n"
           "sizes and both paired and unpaired rows. Historical scores from other\n"
           "protocols are not targets or evidence of significant improvements.\n\n"
           if t2_allowed else "")
        + ("## This session must use tier T1\n"
           "A T1 program overrides `train_image_op(im, rng)` and rewrites its own\n"
           "TRAINING images before the frozen backbone sees them — re-encode at a\n"
           "chosen quality, resample, blur, build a pseudo-fake. None of that is\n"
           "expressible at T0, where the feature cache is fixed. Evaluation is\n"
           f"untouched, so your row stays comparable to the archive.\n"
           f"Cost: ~{t1_rows} training rows rebuilt from pixels, minutes not\n"
           "seconds. The full-tier main run uses the same evaluation cohort and\n"
           "collection-paired gate for all tiers. Set `tier = \"T1\"`.\n\n"
           if t1_allowed else
           ("" if t2_allowed else
            "## Tier\n"
            "T0 only this session: read the cached views, change what happens\n"
            "after the backbone. Do not set `tier = \"T1\"` or `\"T2\"` — they will\n"
            "be refused; another session is carrying those axes this\n"
            "iteration.\n\n"))
        + f"## What to deliver\n"
        f"Write {n_programs} program(s), named exactly: {names}. Other sessions "
        f"write to other names, so using yours is what stops them clobbering "
        f"each other.\n\n"
        f"## Budget\n"
        f"You have {max_turns} turns. Analysis and prototyping must be finished "
        f"within the first {budget}; spend the rest writing. An iteration that "
        f"ends without a written program produces nothing, no matter how good "
        f"the analysis was.\n\n"
        f"Read the history first, then follow the workflow in your instructions."
    )


def append_summary(path: str, rows: list[dict]) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def commit_iteration(run_dir, rows, frontier):
    """A write-ahead record makes archive/frontier recovery idempotent."""
    journal = os.path.join(run_dir, ".commit.json")
    if rows is not None:
        atomic_json(journal, {"rows": rows, "frontier": frontier})
    elif os.path.exists(journal):
        with open(journal) as fh:
            saved = json.load(fh)
        rows, frontier = saved["rows"], saved["frontier"]
    else:
        return
    archive = os.path.join(run_dir, "evolution_summary.jsonl")
    existing = set()
    if os.path.exists(archive):
        with open(archive, "r+b") as fh:
            while True:
                pos = fh.tell()
                line = fh.readline()
                if not line:
                    break
                try:
                    row = json.loads(line)
                    existing.add((row.get("iteration"), row.get("system")))
                    if not line.endswith(b"\n"):
                        fh.write(b"\n")
                except ValueError:
                    if fh.read(1):
                        raise ValueError("archive corruption before final line")
                    fh.truncate(pos)
                    break
    append_summary(archive, [r for r in rows if (r.get("iteration"), r.get("system")) not in existing])
    atomic_json(os.path.join(run_dir, "frontier.json"), frontier)
    os.unlink(journal)


def score_row(iteration: int, cand: dict, record, best_auc: float) -> dict:
    """One evolution_summary line: what was claimed, and what happened."""
    row = {
        "iteration": iteration,
        "system": cand["name"],
        "axis": cand.get("axis", "?"),
        "hypothesis": cand.get("hypothesis", ""),
        "base": cand.get("base", ""),
        "ok": record.ok,
        "tier": record.tier,
        "fingerprint": record.fingerprint,
        "protocol": PROTOCOL,
        "wall_seconds": round(record.wall_seconds, 1),
    }
    if not record.ok:
        row["outcome"] = "failed"
        row["error"] = re.sub(r"/(?:mnt|home|root|tmp)/[^\s'\"]+", "<runtime-path>",
                              record.error.strip().splitlines()[-1])[:300] if record.error else ""
        # Keep stage/function/line evidence without exposing private data paths.
        if record.error:
            frames = re.findall(r'File "([^"]+)", line (\d+), in (\w+)', record.error)
            row["failure_frames"] = [dict(module=os.path.basename(p), line=int(line), function=fn)
                                     for p, line, fn in frames[-4:]]
        return row

    res = record.result.to_dict()
    row.update({
        "auc": res["auc"],
        "overlap_bucket": res["by_scale"].get("short_side_512_1024"),
        "format_gap": res["format_gap"],
        "scale_gap": res["scale_gap"],
        "fpr_at_tpr95": res["fpr_at_tpr95"],
        "clears_nulls": res["clears_nulls"],
        "nulls": res.get("nulls"),
        "dataset_separability": res.get("dataset_separability"),
        "delta": round(res["auc"] - best_auc, 4) if best_auc else None,
        "views": res["views"],
        "xdev_mean": res["xdev_mean"],
        "xdev_joint": res["xdev_joint"],
        "xdev_coverage": res.get("xdev_coverage"),
        # The v3 objective and its per-dimension breakdown. `xdev_joint` stays
        # beside it: it is the number the v2.3 archive is in, and the two must
        # remain separable when the saturated collections stop steering.
        "objective": res.get("objective"),
        "surface": res.get("surface"),
        "feedback_collections": res.get("feedback_collections"),
        "cross_source": res["cross_source"],
        "n_train": res["n_train"],
        # Which variants the format gap covered. Without this the gap is not
        # comparable between programs, and a coverage artefact reads as an
        # eighteen-fold robustness win.
        "format_gap_variants": res["format_gap_variants"],
        "cost": res["cost"],
        # The joint-objective fields. These were computed from the day the
        # objective changed but never copied here, so all 185 rows written
        # before 2026-09-15 carry an AUROC and nothing else — which is why we
        # could not tell, without re-running, whether any archived program
        # produces a per-image score at all.
        "bacc": res["bacc"],
        "joint": res["joint"],
        "threshold": res["threshold"],
        "batch_shift": res["batch_shift"],
    })
    if record.duplicate_of:
        # Same ranking as a program already in the archive, so it is the same
        # program by any measure that matters. Never allowed to claim the
        # frontier: one idea should be credited once.
        row["duplicate_of"] = record.duplicate_of
        row["outcome"] = "duplicate"
        return row
    if record.verdict is not None:
        row["gate"] = record.verdict.to_dict()
        row["outcome"] = "accepted" if record.verdict.accept else "rejected"
    else:
        row["outcome"] = "scored"
    return row


# How much the cross-source mean may fall before a dev gain is treated as
# overfitting rather than progress. Not zero: cross-source AUROC over a few
# thousand images wobbles in the third decimal, and a hard zero would make
# promotion a coin flip on noise.
XDEV_TOLERANCE = 0.002

# How far the in-distribution score may fall while a held-out gain is still
# treated as real. Wider than XDEV_TOLERANCE on purpose: once the held-out layer
# leads, some dev loss is the expected shape of a candidate that stops fitting
# three generator families and starts generalising.
DEV_FLOOR_TOLERANCE = 0.01


def takes_frontier(row: dict, best: dict, xdev_floor: float | None = None
                   ) -> tuple[bool, str]:
    """Whether a scored candidate should become the new frontier.

    Two conditions, and the second is the one that was missing. A candidate in
    an earlier run scored 0.9637 on dev — above the 0.9577 frontier, and the
    paired gate accepted it — while its cross-source mean fell to 0.9526,
    below the plain linear probe's 0.9586. Dev has three held-out generator
    families; a search pointed at it for long enough will fit them. Requiring
    that the out-of-distribution score not regress is what stops that from
    being recorded as progress.

    ``xdev_floor`` is the best cross-source mean any promoted candidate has
    reached, and the tolerance is measured against *that* rather than against
    whatever is currently on the frontier. Comparing to the current frontier is
    what the first version did, and it does not enforce the rule it states: each
    promotion may give up 0.0019 and pass, so the floor walks downward without
    a single step ever tripping the check. It did. Over six promotions after the
    leak reset, dev rose 0.0019 while cross-source fell 0.0026 and
    CommunityForensics — the one of the two sets not separable by container
    alone — fell 0.0044. Anchoring the floor costs nothing when the search is
    genuinely improving and stops exactly that drift when it is not.
    """
    if row.get("outcome") not in {"scored", "accepted"}:
        return False, "candidate did not pass admission gates"
    # Joint objective: the mean of AUROC and balanced accuracy.
    #
    # Sixty-one iterations optimised AUROC alone and produced a program that
    # emits within-batch ranks — AUROC 0.9931, and a balanced accuracy that at
    # any frozen threshold is decided by the evaluated set's class ratio rather
    # than by the detector. AUROC is invariant to exactly the defect that makes
    # the program unusable in the table this work is measured against, so on its
    # own it was never going to apply pressure against it.
    # Which score leads, and why it changed on 2026-09-15.
    #
    # Until now dev led: a candidate had to beat the incumbent on 4,444
    # in-distribution images, and cross-source only had a veto. That rule cost
    # us. After i44, fourteen of thirty evaluable candidates scored better
    # cross-source than the frontier and none of them were promoted, because
    # dev had already saturated -- it holds three held-out generator families,
    # and the frontier sat unmoved for six iterations while every iteration kept
    # producing candidates the criterion discarded.
    #
    # With L3 in place -- twelve benchmarks, 4,000 stratified images each, all
    # outside the workspace -- the held-out signal is no longer two small sets
    # worth only a veto. So it leads, in the units the comparison table is
    # actually built from, and dev becomes a floor rather than the target.
    #
    # The honest cost, stated here so it is not discovered later: L3 is now a
    # model-selection surface, not a generalisation estimate. L4 stays sealed
    # and is the only number that estimates generalisation.
    lead = "xdev_joint" if row.get("xdev_joint") is not None else (
        "joint" if row.get("joint") is not None else "auc")
    # v3: when the spec names feedback collections, the objective built from
    # them leads instead. `xdev_joint` averaged every collection equally, and
    # five of the nine were saturated -- they carried 56% of the weight while
    # holding 16% of the remaining headroom, so the search spent its gradient
    # on benchmarks that had none left. The objective also carries the
    # robustness pool, which `xdev_joint` never did: `takes_frontier` read no
    # format, scale or FPR term at all, so twenty-one rounds paid nothing for
    # surviving a re-encode.
    if row.get("objective") is not None and row.get("feedback_collections"):
        lead = "objective"
    cand_v = row.get(lead)
    if cand_v is None:
        return False, ""
    # A T2-only run requires xdev_joint: a T0 candidate has no held-out
    # re-extraction and therefore no xdev_joint. Allowing it to promote on
    # `joint` alone contaminates the frontier with incomparable scores --
    # future T2 candidates must beat an xdev_joint that does not exist, so
    # they either skip the comparison (first-candidate-wins) or crash on
    # `None <= float`. Refuse here rather than downstream.
    if lead != "xdev_joint" and row.get("xdev_joint") is None:
        # The candidate has no held-out score. Only block if the frontier
        # already has one -- if xdev_joint has never been populated we are
        # in the Phase 0 / early bootstrap window and should fall through.
        if "xdev_joint" in best and best["xdev_joint"] is not None:
            return False, (
                "candidate has no xdev_joint (T0 program in a T2 run); "
                "cannot compare against a frontier that has one"
            )
    # An incumbent recorded before the lead metric existed cannot be compared
    # against one. `best` holds a dev AUROC of 0.9931 while a candidate's
    # `xdev_joint` is around 0.88, so falling back to the old key is not a
    # higher bar -- it means **nothing can ever be promoted**, which is what
    # iteration 62 was about to spend a night demonstrating. Different units are
    # not a harder comparison, they are not a comparison. Treat the axis as
    # unoccupied; the dev floor and the cross-source veto below still apply, and
    # the first candidate measured on the new axis establishes it.
    if lead not in best or best[lead] is None:
        best_v = None
    else:
        best_v = best[lead]
        if best_v is not None and cand_v <= best_v:
            return False, ""
    auc = row.get("auc") or cand_v

    # Dev floor. A program can lift the L3 mean while becoming degenerate in
    # distribution; requiring that dev not fall far is what keeps the lead score
    # from being gamed by a candidate that has simply stopped working on the
    # data it was fitted on.
    cand_dev = row.get("joint") if row.get("joint") is not None else row.get("auc")
    best_dev = best.get("joint", best.get("auc"))
    if (cand_dev is not None and best_dev is not None
            and cand_dev < best_dev - DEV_FLOOR_TOLERANCE):
        return False, (
            f"held-out {lead}={cand_v:.4f} but dev {cand_dev:.4f} < "
            f"{best_dev:.4f} - {DEV_FLOOR_TOLERANCE}; degenerate in distribution"
        )

    cand_x = row.get("xdev_mean")
    # The high-water mark, not the incumbent. `best` is only the fallback for a
    # fresh run that has promoted nothing yet.
    floor = xdev_floor if xdev_floor is not None else best.get("xdev_mean")
    if cand_x is not None and floor is not None and cand_x < floor - XDEV_TOLERANCE:
        return False, (
            f"{lead}={cand_v:.4f} but cross-source AUROC {cand_x:.4f} "
            f"< {floor:.4f} (best ever promoted); the joint gain is coming from "
            f"balanced accuracy while ranking regresses"
        )
    return True, ""


def xdev_high_water(run_dir: str, since_iteration: int = 0) -> float | None:
    """Best cross-source mean among promoted, non-leaking candidates.

    Leaking rows are excluded because their cross-source numbers were bought
    with the labels — one of them reached exactly 1.0 — and a floor set from
    those would reject every honest candidate forever.

    ``since_iteration`` bounds it to the current lineage, and the reason is a
    judgement call worth stating rather than burying. The best honest
    cross-source mean in this archive is 0.9862, reached at iteration 4, while
    the frontier that survived the leak reset sits at 0.9761 with a much higher
    dev. Anchoring to the all-time mark would demand a candidate beat iteration
    4 out-of-distribution *and* iteration 43 in-distribution — Pareto dominance,
    which is a different promotion rule, not a repair of this one. Bounding to
    the lineage fixes what is actually broken: tolerance measured against a
    moving reference, which let the floor walk down 0.0026 over six promotions
    without one step tripping the check.
    """
    path = os.path.join(run_dir, "evolution_summary.jsonl")
    if not os.path.exists(path):
        return None
    leaking = _leaking_systems()
    best = None
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("promoted") or r.get("system") in leaking:
            continue
        m = re.match(r"cand_i(\d+)_", str(r.get("system", "")))
        if since_iteration and (not m or int(m.group(1)) < since_iteration):
            continue
        x = r.get("xdev_mean")
        if x is not None and (best is None or x > best):
            best = x
    return best


def run(args: argparse.Namespace) -> None:
    run_dir = os.path.join(ROOT, "logs", args.run_name)
    os.makedirs(os.path.join(run_dir, "sessions"), exist_ok=True)
    import fcntl
    run_lock = open(os.path.join(run_dir, ".controller.lock"), "w")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    commit_iteration(run_dir, None, None)
    summary_path = os.path.join(run_dir, "evolution_summary.jsonl")
    frontier_path = os.path.join(run_dir, "frontier.json")
    finalized_path = os.path.join(run_dir, "finalized.json")

    if os.path.exists(finalized_path):
        print(f"run '{args.run_name}' is finalised; start a new --run-name.")
        raise SystemExit(1)

    global ENDPOINTS
    ENDPOINTS = (parse_endpoints(args.propose_endpoints)
                 if args.propose_endpoints else default_endpoints())
    print(f"proposer endpoints ({len(ENDPOINTS)}):")
    for k, ep in enumerate(ENDPOINTS):
        print(f"  [{k}] {ep['base_url']}  key={'set' if ep['api_key'] != 'EMPTY' else 'none'}")

    print(f"loading workspace [{args.backbone}] ...", flush=True)
    ws = Workspace.load(args.backbone, xdev_dir=args.xdev_dir, warm=False)
    print(f"  train n={len(ws.train)}  dev variants={list(ws.dev)}")

    # Aggregate facts about the held-out layer, for the limited-disclosure brief.
    # Counts only — never set names, never per-set scores. Derived from the sets
    # the workspace actually loaded rather than from a constant, so the brief
    # cannot drift away from what is really being scored.
    held_out = None
    if args.xdev_dir and ws._xdev_paths:
        try:
            n_img = sum(len(b) for b in ws.xdev_for(("raw",)).values())
        except Exception:  # noqa: BLE001
            n_img = "?"
        held_out = {"n_sets": len(ws._xdev_paths), "n_images": n_img}
        print(f"  held-out: {held_out['n_sets']} sets, {held_out['n_images']} images "
              f"(agent-unreadable, from {args.xdev_dir})")

    frontier = (
        json.load(open(frontier_path)) if os.path.exists(frontier_path) else {"best": {}}
    )
    if frontier["best"] and frontier.get("protocol") != PROTOCOL:
        raise RuntimeError("evaluation protocol changed; use a new run name")

    # Phase 0: baselines. The reference scores also anchor the paired gate.
    baselines = (["baseline_main_reference"] if args.common_eval else
                 ["baseline_lora_alllinear"] if args.require_tier == "T2" else BASELINES)
    baseline_cls = load_program(BASELINES[0])
    cards = list(dict.fromkeys(int(g) for g in os.environ.get("TRAIN_GPUS", "0").split(",") if g.strip()))
    reference_dir = os.path.join(run_dir, "private") if args.common_eval or args.require_tier == "T2" else ""

    def make_spec(name, tier, reference=False):
        return {"name": name, "root": ROOT, "backbone": args.backbone,
                "xdev_dir": args.xdev_dir, "baseline": BASELINES[0],
                "t1_limit": args.t1_rows, "state_dir": os.path.join(run_dir, "states"),
                "reference_dir": reference_dir, "make_reference": reference,
                "require_tier": "" if reference else tier,
                "allowed_tiers": ["T0", "T1", "T2"], "common_eval": args.common_eval,
                "seed": args.seed,
                "wall_limit": max(3600, TIER_WALL_LIMIT[tier]) if reference else TIER_WALL_LIMIT[tier],
                "protocol": PROTOCOL}

    seen_fingerprints: dict[str, str] = {}
    if os.path.exists(summary_path):
        for line in open(summary_path):
            r = json.loads(line)
            if r.get("fingerprint"):
                seen_fingerprints.setdefault(r["fingerprint"], r["system"])
    if not frontier["best"]:
        print("\nPhase 0: baselines")
        rows = []
        for name in baselines:
            tier = "T0" if args.common_eval else args.require_tier or "T0"
            payloads = list(run_queue([make_spec(name, tier, reference=bool(reference_dir))],
                                     cards, run_dir, interrupted=should_stop))
            if not payloads or not payloads[0][1].get("ok"):
                raise RuntimeError("reference failed: " + str(payloads[-1][1] if payloads else "interrupted"))
            rec = RunRecord.from_dict(payloads[0][1]["record"])
            if not rec.ok:
                raise RuntimeError("reference failed: " + rec.error)
            row = score_row(0, {"name": name, "axis": "baseline"}, rec, 0.0)
            rows.append(row)
            print(f"  {name:26s} auc={row.get('auc')} "
                  f"overlap={row.get('overlap_bucket')} fmt_gap={row.get('format_gap')}")

            if row.get("auc") and row["auc"] > frontier["best"].get("auc", 0):
                frontier["best"] = {
                    "system": name, "auc": row["auc"],
                    "joint": row.get("joint"),
                    "xdev_joint": row.get("xdev_joint"),
                    "xdev_mean": row.get("xdev_mean"),
                    "bacc": row.get("bacc"),
                    "overlap_bucket": row.get("overlap_bucket"),
                }
        frontier["protocol"] = PROTOCOL
        commit_iteration(run_dir, rows, frontier)

    skill = open(SKILL_PATH).read()

    start_iter = (
        max(args.start_iteration, _max_iteration(summary_path) + 1) if os.path.exists(summary_path) else args.start_iteration
    )
    # One iteration's proposals are generated while the previous one's
    # candidates are fitted and evaluated. The two halves are comparable in cost
    # -- about fifteen minutes of generation against two minutes for a T0
    # candidate and roughly twenty for a T2 one -- so running them in sequence
    # leaves the proposer idle half the time and the training cards idle the
    # other half. Proposing ahead costs one batch of programs in memory.
    prefetch = ThreadPoolExecutor(max_workers=args.proposal_window + 1)
    session_pool = ThreadPoolExecutor(max_workers=args.parallel)
    scoring = ScoringPool(cards, run_dir, interrupted=should_stop)
    pending = {}

    def slot_tier(slot):
        return args.require_tier or ("T2" if slot < args.t2_slots else
                                    "T1" if slot < args.t2_slots + args.t1_slots else "T0")

    def enqueue_candidate(name):
        match = re.fullmatch(r"cand_i\d+_s(\d+)_\d+", name)
        if match and not should_stop():
            scoring.submit(make_spec(name, slot_tier(int(match[1]))))

    def build_session(iteration: int, n_par: int, lenses: list, frontier_snap: dict):
        """Bind one iteration's session factory. Closure over the snapshot.

        The snapshot matters: scoring writes `frontier['best']` as candidates
        promote, and a proposal thread reading the live dict could see a
        half-updated record. It is deep-copied at submit time.
        """
        def one_session(slot: int) -> tuple[int, object]:
            axis, lens = lenses[slot]
            # Retrievals made during this session are attributed to the name the
            # session was told to write, so credit lands on the right candidate.
            set_session_tag(f"cand_i{iteration}_s{slot}_0")
            # Round-robin over the configured endpoints so concurrent sessions do
            # not all queue behind one server. The remote instances plus the
            # local one is enough for three sessions without contention, and it
            # frees the local cards for training, which is the point: propose
            # and score are the two halves of the budget and they overlap.
            ep = ENDPOINTS[slot % len(ENDPOINTS)]
            proposer = QwenProposer(
                base_url=ep["base_url"], api_key=ep["api_key"],
                max_tokens=args.max_tokens, temperature=args.temperature
            )
            return slot, proposer.run(
                system_prompt=skill,
                task_prompt=render_task(
                    iteration, run_dir, frontier_snap, args.max_turns, slot,
                    axis, lens,
                    views=ws.available,
                    untested=_untested_views(run_dir, ws.available),
                    t1_allowed=slot_tier(slot) == "T1",
                    t1_rows=args.t1_rows,
                    t2_allowed=slot_tier(slot) == "T2",
                    held_out=held_out,
                ),
                transcript_path=os.path.join(
                    run_dir, "sessions", f"iter{iteration}_s{slot}.jsonl"
                ),
                max_turns=args.max_turns,
                wall_limit=args.propose_timeout,
            )
        return one_session

    for i in range(max(0, args.iterations - start_iter + 1)):
        if should_stop():
            break
        iteration = start_iter + i
        best_auc = frontier["best"].get("auc", 0.0)
        print(f"\n{'─' * 62}\nIteration {iteration}  "
              f"frontier={frontier['best'].get('system')} @ {best_auc}")

        t0 = time.time()
        # Sessions run concurrently against the replicas on the endpoint list.
        # The upstream measurement is 27.8 tok/s per stream at TP=1 versus 47.4
        # at TP=2, so this layout only wins because the streams overlap — a
        # serial loop should go back to one wide replica.
        n_par = args.parallel
        lenses = [LENSES[(iteration + k) % len(LENSES)] for k in range(n_par)]

        # Consume the proposals generated while the previous iteration was
        # being scored, and immediately start generating the next batch so it
        # overlaps with this iteration's fitting.
        # Bound feedback lag by committed rounds, while session completion
        # feeds the GPU queue even if the oldest round has a slow candidate.
        for nxt in range(iteration, min(args.iterations, iteration + args.proposal_window) + 1):
            if nxt in pending or should_stop():
                continue
            next_lenses = [LENSES[(nxt + k) % len(LENSES)] for k in range(n_par)]
            snapshot = copy.deepcopy(frontier)
            snapshot_path = os.path.join(run_dir, f"proposal_{nxt}.frontier.json")
            if os.path.exists(snapshot_path):
                snapshot = json.load(open(snapshot_path))
            else:
                atomic_json(snapshot_path, snapshot)
            pending[nxt] = prefetch.submit(
                propose_iteration, nxt, next_lenses, n_par,
                build_session(nxt, n_par, next_lenses, snapshot), summary_path, enqueue_candidate,
                session_pool)
        proposal = pending.pop(iteration).result()
        written, session_stats = proposal["written"], proposal["session_stats"]
        if not written:
            print("  no candidates; continuing")
            commit_iteration(run_dir, [{"iteration": iteration, "system": None,
                              "outcome": "no_candidates", "sessions": session_stats}], frontier)
            continue
        # `.get`, not `[...]`: a missing key here used to abort the whole run
        # after the proposals had already been generated and written to disk,
        # which threw away the expensive half of the iteration. The proposals
        # are what matter; the wall time is a progress line.
        print(f"  propose wall={proposal.get('wall', 0.0):.0f}s for "
              f"{len(written)} candidate(s)")

        rows = []
        # One candidate per card, in its own process.
        #
        # The loop below used to be sequential: a T2 candidate held one GPU for
        # forty minutes while the other three sat at 0%. An iteration's wall
        # clock was the sum of its candidates when it should be the maximum, so
        # three candidates cost two hours instead of forty minutes. That is the
        # whole reason the search appeared to be stuck on a handful of programs.
        #
        # A process per candidate rather than threads: `Workspace._cache` and
        # `FeatureBundle._gpu` are mutable dicts keyed by (device, view) that
        # every candidate writes to, and two candidates scoring in one process
        # would race on them. The boundary also lets each worker set
        # CUDA_VISIBLE_DEVICES before any CUDA call, so every card is genuinely
        # private -- `pick_device()` inside a worker resolves to its own card
        # because that card is the only one it can see.
        #
        # Order is preserved and all promotion happens in this process, after
        # collection, so `takes_frontier` sees candidates in the same sequence it
        # always did and the frontier is not a function of which worker finished
        # first.
        scorable: list[dict] = []
        for cand in written:
            try:
                from proposer.sandbox import run_python as sandbox_python
                name = cand["name"]
                if not name.isidentifier():
                    raise ValueError("invalid program identifier")
                imported = sandbox_python(f"import json; from programs.{name} import PROGRAM; "
                                          "print(json.dumps({'tier': getattr(PROGRAM, 'tier', 'T0')}))")
                if imported.returncode:
                    raise ValueError(imported.stderr[-500:])
                got = json.loads(imported.stdout.strip().splitlines()[-1])["tier"]
            except Exception as exc:  # noqa: BLE001
                rows.append({"iteration": iteration, "system": cand["name"],
                             "outcome": "failed", "error": f"import: {exc}"[:300]})
                print(f"  {cand['name']:26s} import failed")
                continue
            # A T2-only run must not score T0 programs. They have no
            # `lora_plan`, so they run on frozen cached features in sixteen
            # seconds, carry no xdev_joint, and -- before takes_frontier was
            # fixed -- promoted on the joint axis and poisoned the frontier with
            # a null lead score, crashing every subsequent iteration.
            #
            # Refused rather than scored-and-rejected because scoring one costs
            # a third of an iteration's proposal budget and reports a dev AUROC
            # that reads like a result. The proposer still sees it: the row goes
            # into the summary with the reason, so the feedback that the run is
            # T2-only survives.
            if args.require_tier or args.common_eval:
                want = slot_tier(cand["slot"])
                if got != want:
                    msg = (f"declared tier {got!r} but this run is {want}-only; "
                           f"a {want} program must declare "
                           + ("`lora_plan`" if want == "T2" else "`train_image_op`"))
                    rows.append({"iteration": iteration, "system": cand["name"],
                                 "outcome": "failed", "tier": got, "error": msg})
                    print(f"  {cand['name']:26s} failed    wrong tier ({got}, want {want})")
                    settle(cand["name"], accepted=False)
                    continue
            cand["tier"] = got
            scorable.append(cand)

        records: dict[str, RunRecord] = {}
        if scorable:
            # From the environment, not a flag: `TRAIN_GPUS` is already the
            # variable `pick_device()` reads, and a second source of truth for
            # "which cards may train" is how a worker ends up on the vLLM card.
            cards = [int(g) for g in
                     os.environ.get("TRAIN_GPUS", "0").split(",")
                     if g.strip().isdigit()] or [0]
            specs = []
            for k, cand in enumerate(scorable):
                # Round-robin over the cards, so a batch of three uses three of
                # the four and a batch of four uses all of them. `% budget` and
                # not `% len(cards)`: the pools must be the cards this batch
                # actually runs on, or leftovers from the previous candidate
                # would still be resident when the next one takes the card.
                specs.append(make_spec(cand["name"], cand["tier"]))
            print(f"  scoring {len(scorable)} candidate(s) on "
                  f"{cards} (bounded queue)")

            futures = {spec["name"]: scoring.submit(spec) for spec in specs}
            payloads = {name: future.result() for name, future in futures.items()}
            if should_stop():
                break
            for cand in scorable:
                name = cand["name"]
                payload = payloads[name]
                if not payload.get("ok") or payload.get("record") is None:
                    rows.append({"iteration": iteration, "system": name,
                                 "outcome": "failed",
                                 "error": (payload.get("error") or "")[-400:]})
                    print(f"  {name:26s} worker failed")
                    continue
                rec = RunRecord.from_dict(payload["record"])
                records[name] = rec
                # Dedup runs here, not in the worker: the fingerprint registry
                # is shared, and a worker reading a private copy would call
                # duplicates by a different rule depending on which candidate
                # finished first. Applied in candidate order for the same reason.
                fp = rec.fingerprint
                if fp and seen_fingerprints is not None:
                    prior = seen_fingerprints.get(fp)
                    if prior and prior != name:
                        rec.duplicate_of = prior
                    else:
                        seen_fingerprints[fp] = name

        for cand in scorable:
            rec = records.get(cand["name"])
            if rec is None:
                continue
            row = score_row(iteration, cand, rec, best_auc)
            rows.append(row)
            print(f"  {cand['name']:26s} {row['outcome']:9s} auc={row.get('auc')} "
                  f"xj={row.get('xdev_joint')} cov={row.get('xdev_coverage')} "
                  f"gap={row.get('format_gap')}")

            settle(cand["name"], accepted=row.get("outcome") == "accepted")

            took, why = takes_frontier(row, frontier["best"],
                                       xdev_floor=xdev_high_water(
                                           run_dir,
                                           since_iteration=frontier.get("lineage_start", 0)))
            # Recorded in the archive, not just printed. The archive is the
            # proposer's only memory: a candidate whose promotion was refused
            # still shows `accepted` (it passed the paired gate), so without
            # this the highest AUC in the history is a candidate that was
            # rejected for cross-source regression — and the proposer rebuilds
            # it. That happened twice, at iterations 15 and 16.
            row["promoted"] = took
            if why:
                row["promotion_refused"] = why
            if took:
                # Every metric the promotion rule reads has to be stored, or
                # the next comparison is made against a record that does not
                # contain the thing being compared. Storing only auc and
                # xdev_mean broke `takes_frontier` in both directions at once:
                # the lead check saw no `xdev_joint` and treated the axis as
                # unoccupied (accept anything), while the dev floor fell back to
                # `auc` and compared a candidate's `joint` against it (reject
                # almost everything). At iteration 65 that rejected
                # cand_i65_s2_0 at xdev_joint 0.9304 while promoting
                # cand_i65_s1_0 at 0.9300 -- the worse of the two.
                frontier["best"] = {
                    "system": cand["name"],
                    "auc": row["auc"],
                    "joint": row.get("joint"),
                    "xdev_joint": row.get("xdev_joint"),
                    "xdev_mean": row.get("xdev_mean"),
                    "bacc": row.get("bacc"),
                    "overlap_bucket": row.get("overlap_bucket"),
                    "iteration": iteration,
                }
                print("    NEW BEST")
            elif why:
                print(f"    not promoted: {why}")

        if not rows:
            rows = [{"iteration": iteration, "system": None, "outcome": "no_candidates"}]
        rows[-1]["sessions"] = session_stats
        commit_iteration(run_dir, rows, frontier)

    # The prefetch worker may still be generating the next batch. Cancel rather
    # than wait: leaving it running would hold a vLLM connection open past the
    # end of the run, and waiting would delay a shutdown by up to a full
    # proposal timeout for a batch nobody will score.
    for future in pending.values():
        future.cancel()
    prefetch.shutdown(wait=False)
    session_pool.shutdown(wait=False, cancel_futures=True)
    scoring.close()

    if not should_stop():
        atomic_json(os.path.join(run_dir, "completed.json"), {"last_iteration": args.iterations, "protocol": PROTOCOL})
    print(f"\n{'Stopped' if should_stop() else 'Done'}. frontier={json.dumps(frontier['best'], ensure_ascii=False)}")
    print(f"history: {summary_path}")


def propose_iteration(iteration: int, lenses: list, n_par: int, one_session,
                      summary_path: str, on_ready=None, session_pool=None) -> dict:
    """Run one iteration's proposal sessions and collect the candidates.

    Split out of the main loop so it can run in a background thread while the
    previous iteration's candidates are still being scored. Those two halves
    take about the same time -- roughly fifteen minutes of generation against a
    few minutes to half an hour of fitting and evaluation, depending on the
    tier -- and running them in sequence spends half the wall clock idle on each
    side. Proposing ahead costs nothing but the memory of one batch of
    programs.
    """
    checkpoint = os.path.join(os.path.dirname(summary_path), f"proposal_{iteration}.json")
    if os.path.exists(checkpoint):
        with open(checkpoint) as fh:
            proposal = json.load(fh)
        if on_ready:
            for cand in proposal["written"]:
                on_ready(cand["name"])
        return proposal
    results: list[tuple[int, object]] = []
    missing_slots = []
    for slot in range(n_par):
        saved_path = os.path.join(os.path.dirname(summary_path), "sessions", f"iter{iteration}_s{slot}.completed.json")
        if os.path.exists(saved_path):
            saved = json.load(open(saved_path))
            stats = {k: v for k, v in saved["stats"].items() if k in SessionStats.__dataclass_fields__}
            results.append((slot, ProposerResult(ok=True, stats=SessionStats(**stats),
                            final_text=saved["final_text"], written=saved["written"])))
            if on_ready:
                for name in saved["written"]:
                    on_ready(name)
        else:
            missing_slots.append(slot)
    # Sharing a fixed-size pool lets the next round replace a finished session
    # while a slow peer is still running, without multiplying LLM concurrency.
    with (nullcontext(session_pool) if session_pool is not None
          else ThreadPoolExecutor(max_workers=n_par)) as pool:
        futures = [pool.submit(one_session, k) for k in missing_slots]
        for fut in as_completed(futures):
            try:
                slot, pr = fut.result()
                results.append((slot, pr))
                saved_path = os.path.join(os.path.dirname(summary_path), "sessions", f"iter{iteration}_s{slot}.completed.json")
                atomic_json(saved_path, {"stats": pr.stats.to_dict(), "final_text": pr.final_text,
                                       "written": pr.written})
                if on_ready:
                    for name in pr.written:
                        on_ready(name)
            except CancelledError:
                # Shutdown must not publish a partial proposal as a completed
                # round; finished per-session checkpoints remain resumable.
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"  session crashed: {type(exc).__name__}: {exc}")
    results.sort()

    candidates: list[dict] = []
    session_stats = {}
    for slot, pr in results:
        axis, _ = lenses[slot]
        session_stats[f"s{slot}"] = pr.stats.to_dict()
        print(f"  session {slot} [axis {axis}]: "
              f"turns={pr.stats.turns} tools={pr.stats.tool_calls} "
              f"errs={pr.stats.tool_call_errors} "
              f"written={pr.stats.programs_importable} "
              f"{pr.stats.wall_seconds:.0f}s")
        # Files written are the source of truth; the CANDIDATES block only
        # supplies axis and hypothesis when it survived the reply.
        described = {c["name"]: c for c in parse_candidates(pr.final_text)}
        for name in dict.fromkeys(pr.written):
            c = described.pop(name, {"name": name, "axis": "", "hypothesis": "",
                                     "base": ""})
            c["axis"] = c.get("axis") or axis
            c["slot"] = slot
            candidates.append(c)
        for name in described:
            # Announced but never written: worth recording, not scoring.
            print(f"  session {slot} announced {name} without writing it")

    written = [c for c in candidates if os.path.exists(
        os.path.join(ROOT, "programs", f"{c['name']}.py"))]
    missing = [c["name"] for c in candidates if c not in written]
    if missing:
        print(f"  announced but never written: {missing}")
    # `wall` is the slowest session, which is what the caller reports: the
    # sessions run concurrently, so the iteration's proposal cost is the maximum
    # and not the sum. Extracting this block into a function dropped the key --
    # the caller reads `proposal['wall']` and the first execution of this path
    # died on the KeyError before a single candidate was scored.
    wall = max((s.get("wall_seconds", 0.0) for s in session_stats.values()),
               default=0.0)
    proposal = {"written": written, "session_stats": session_stats, "wall": wall}
    atomic_json(checkpoint, proposal)
    return proposal


def _max_iteration(path: str) -> int:
    best = 0
    with open(path) as f:
        for line in f:
            try:
                best = max(best, json.loads(line).get("iteration", 0))
            except json.JSONDecodeError:
                continue
    return best


def main() -> None:
    # Line-buffered stdout: this loop is always watched through a redirected
    # log, and block buffering makes a running iteration look like a hang.
    sys.stdout.reconfigure(line_buffering=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=5, help="absolute final iteration (inclusive), including restarts")
    ap.add_argument("--start-iteration", type=int, default=1)
    ap.add_argument("--common-eval", action="store_true", help="all tiers share a fixed evaluation cohort and collection gate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proposal-window", type=int, default=3, help="maximum rounds proposed ahead of the current uncommitted round")
    ap.add_argument("--run-name", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--backbone", default="dinov3_h16")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--parallel", type=int, default=3,
                    help="concurrent proposer sessions per iteration")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--propose-timeout", type=float, default=1800.0)
    ap.add_argument(
        "--xdev-dir", default="",
        help="directory holding xdev_*.npz OUTSIDE the workspace. Set this to "
             "the validation subsets dir to make the validation layer "
             "unreadable by the proposer; empty keeps the legacy in-workspace "
             "sets, which the visibility audit found were read 135 times.",
    )
    ap.add_argument(
        "--t1-rows", type=int, default=12000,
        help="training rows a T1 candidate rebuilds from pixels. The whole pool "
             "is 37,231 and costs ~13 min per candidate at 47 img/s; 12,000 "
             "keeps a T1 iteration near the length of the proposer session that "
             "produced it, so the tier does not become the bottleneck. 0 = all.",
    )
    ap.add_argument(
        "--propose-endpoints", default=os.environ.get("RSI_PROPOSER_ENDPOINTS", ""),
        help="comma-separated 'url|key' pairs for the proposer, round-robined "
             "across parallel sessions. Empty uses PROPOSER_BASE_URL or the "
             "local endpoint. Two remote H20 instances over an SSH tunnel plus "
             "the local one lets three sessions run without queueing, and frees "
             "the local cards for training.",
    )
    ap.add_argument(
        "--require-tier", default="",
        help="refuse to score any candidate not declaring this tier. A T2-only "
             "run set to T2 rejects a program without a `lora_plan` before "
             "fitting it: such a program runs on frozen cached features in "
             "seconds, carries no xdev_joint, and reports a dev AUROC that is "
             "not comparable to the held-out score the frontier is set by. "
             "Empty means any tier may be scored.",
    )
    ap.add_argument(
        "--t2-slots", type=int, default=0,
        help="how many of the parallel sessions may adapt the backbone. Slots "
             "are assigned T2 first, then T1, then T0, so --t2-slots 1 "
             "--t1-slots 1 with --parallel 3 gives one of each. A T2 candidate "
             "costs 5.7 min to adapt plus ~3.6 min per view to re-extract, "
             "because adapting the backbone invalidates every cached feature.",
    )
    ap.add_argument(
        "--t1-slots", type=int, default=1,
        help="how many of the parallel sessions may propose a T1 candidate. "
             "T1 costs ~700x a T0 candidate, so licensing every session would "
             "cut the search rate to a third for a tier whose value is not yet "
             "established. The rest stay on T0.",
    )
    ap.add_argument(
        "--search", default="proposer", choices=["proposer", "random", "tpe"],
        help="search strategy; random/tpe are control arms, not yet implemented",
    )
    args = ap.parse_args()
    if args.proposal_window < 0 or args.t1_slots < 0 or args.t2_slots < 0 or args.t1_slots + args.t2_slots > args.parallel:
        ap.error("invalid proposal window or tier slot allocation")

    if args.search != "proposer":
        raise SystemExit(
            f"--search {args.search} is a control arm and is not implemented yet. "
            "The flag exists so adding it later does not mean rewriting the loop."
        )

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    run(args)


if __name__ == "__main__":
    main()
