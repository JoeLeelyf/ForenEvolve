"""End-to-end CPU smoke test of the ForenEvolve search loop.

    python method/scripts/smoke.py --root /tmp/forenevolve_smoke

Runs the real controller (`research_harness.run`) for two rounds over four
slots (T0, T1, T2, T2) and exercises every stage a real run goes through:

    prepare_workspace -> proposal -> delivery preflight -> worker scoring
    (T0 cached features / T1 train_image_op / T2 LoRA adaptation)
    -> deterministic refit, label-permutation and batch-invariance gates
    -> paired collection gate against the reference -> archive + frontier

Three things are replaced, and only these three:

* the backbone is a tiny random CPU module (8-d output) instead of DINOv3;
* the proposer is scripted: it writes a fixed LinearProbe subclass per tier
  instead of calling an LLM endpoint;
* the data is a generated fixture of random PNGs with synthetic labels.

So a pass means the orchestration, gates, budgets and bookkeeping work on this
machine. The numbers it produces carry no scientific meaning whatsoever.
Needs no GPU, no network, no model weights and no dataset; about 1-3 minutes.

``--resume-test`` additionally kills the controller after the first committed
rows and restarts it, checking that interrupted proposals are charged and
closed instead of retried for free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
SOURCE = HERE.parents[1]          # method/
FIXTURE_KEY = "FORENEVOLVE_SMOKE_KEY"


def fake_backbone(name, device="cpu"):
    """A deterministic 8-d encoder with LoRA-targetable q/v projections."""
    import torch
    from harness.features import Backbone

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(3, 8)
            self.v_proj = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.v_proj(torch.tanh(self.q_proj(x.mean(dim=(-2, -1)))))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(55)
        model = Tiny().eval().requires_grad_(False)
    return Backbone(name, lambda x: model(x.float()), 8, (.5, .5, .5), (.5, .5, .5))


# ── worker process: one candidate, CPU only ────────────────────────────────

def worker(spec_path):
    from unittest.mock import patch
    import torch
    from harness import t1, t2, features
    from scripts import score_one

    torch.set_num_threads(2)
    adapt0, extract0, build0 = t2.adapt_backbone, t2.extract_with, t1.build_t1_train
    init0 = features.NativeCropSet.__init__

    def dataset(self, rows, *a, **kw):
        # Fixture rows are loose PNG files addressed by `path`, not MDS shards.
        rows = rows.copy()
        rows["leaf"] = None
        return init0(self, rows, *a, **kw)

    def adapt(*a, **kw):
        a = list(a)
        if len(a) > 4:
            a[4] = "cpu"
        else:
            kw["device"] = "cpu"
        kw["workers"] = 0
        return adapt0(*a, **kw)

    def extract(*a, **kw):
        a = list(a)
        if len(a) > 3:
            a[3] = "cpu"
        else:
            kw["device"] = "cpu"
        kw.update(workers=0, batch_size=128)
        return extract0(*a, **kw)

    def build(*a, **kw):
        kw.update(workers=0, batch_size=16)
        return build0(*a, **kw)

    sys.argv = ["score_one.py", str(spec_path)]
    with patch.object(features, "load_backbone", side_effect=fake_backbone), \
         patch.object(t1, "load_backbone", side_effect=fake_backbone), \
         patch.object(t2, "load_backbone", side_effect=fake_backbone), \
         patch.object(t2, "adapt_backbone", side_effect=adapt), \
         patch.object(t2, "extract_with", side_effect=extract), \
         patch.object(t1, "build_t1_train", side_effect=build), \
         patch.object(features.NativeCropSet, "__init__", dataset), \
         patch.object(torch.cuda, "is_available", return_value=False):
        return score_one.main()


# ── controller process: the real loop with a scripted proposer ─────────────

PROGRAM_TEMPLATE = '''"""Scripted smoke-test candidate ({tier}); not a research result."""
from programs.baseline_linear_probe import LinearProbe


class Candidate(LinearProbe):
    tier = {tier!r}
{extra}

PROGRAM = Candidate
'''

TIER_EXTRA = {
    "T0": "",
    "T1": ("\n    def train_image_op(self, im, rng):\n"
           "        # horizontal flip on training pixels only\n"
           "        return im.transpose(0)\n"),
    "T2": ("\n    lora_plan = dict(rows=32, r=1, alpha=2, epochs=1, batch_size=7,\n"
           "                     targets='attention-qv')\n"),
}


CONTROLLED_FIT = ("\n    def fit(self, train):\n"
                  "        # single-method change against the control: stronger L2\n"
                  "        self.C = 0.5\n"
                  "        super().fit(train)\n")


def controller(root):
    from types import SimpleNamespace
    from unittest.mock import patch
    import research_harness as runner
    from harness.process_queue import ScoringPool, run_queue
    from harness.research import CARD_FIELDS, ResearchStore
    from harness.session import CURRENT

    store = ResearchStore(root)

    class CpuPool(ScoringPool):
        """Same queue and lease logic; the worker command runs this file."""

        def _one(self, spec, submitted):
            card = self.cards.get()
            try:
                result = list(run_queue(
                    [spec], [card], self.run_dir, interrupted=self.interrupted,
                    poll_seconds=.1,
                    command=lambda spec, sf: [sys.executable, str(HERE), "--worker",
                                              str(sf), "--root", str(root)]))
                return result[0][1] if result else {"ok": False, "error": "interrupted"}
            finally:
                self.cards.put(card)

    class ScriptedProposer:
        """Stands in for QwenProposer: writes a research card and one program."""

        def __init__(self, **kwargs):
            models = SimpleNamespace(data=[SimpleNamespace(id="smoke-scripted")])
            self.client = SimpleNamespace(models=SimpleNamespace(list=lambda: models))

        def run(self, **kw):
            name = CURRENT.get()
            a = store.get("assignments", name)
            parent = a.get("parent") or ""
            if parent:
                # Memory must carry the parent's measured evidence.
                assert store.get("results", parent) is not None
                assert parent in json.dumps(a["memory"])
            card = {k: "scripted smoke question" for k in CARD_FIELDS}
            parent_result = store.get("results", parent) if parent else None
            card.update(parent_candidate=parent,
                        control_candidate=parent if parent_result and parent_result.get("ok") else "",
                        knowledge_ids=[], change_target="fit", source_basis="experiment",
                        source_transfer="")
            store.card(name, card)
            extra = TIER_EXTRA[a["tier"]]
            if card["control_candidate"]:
                # Controlled mode: the delivery contract requires exactly one
                # method to differ from the control, so only `fit` changes.
                extra += CONTROLLED_FIT
            code = PROGRAM_TEMPLATE.format(tier=a["tier"], extra=extra)
            (root / "programs" / f"{name}.py").write_text(code)
            Path(kw["transcript_path"]).write_text(
                json.dumps({"kind": "scripted-smoke", "parent": parent}) + "\n")
            return SimpleNamespace(written=[name], final_text="scripted",
                                   stats=SimpleNamespace(to_dict=lambda: {"completion_tokens": 10}))

    with patch.object(runner, "ScoringPool", CpuPool), \
         patch.object(runner, "QwenProposer", ScriptedProposer):
        runner.run(root, [0, 1])


# ── fixture + workspace ────────────────────────────────────────────────────

def smoke_spec(fixture):
    return {
        "version": "research-v3",
        "run_name": "smoke_fixture_only",
        "seed": 0,
        "dataset": {"manifest_dir": str(fixture / "manifests"),
                    "features_dir": str(fixture / "feats"),
                    "backbone": "dinov3_h16", "train_rows": 32,
                    "views": ["raw", "scale_half"]},
        "proposers": [{"base_url": "http://smoke.invalid/v1", "model": "smoke-scripted",
                       "api_key_env": FIXTURE_KEY, "api_style": "openai",
                       "context_window": 32768}],
        "slots": ["T0", "T1", "T2", "T2"],
        "policy": {"literature": True, "sources": False, "history": True,
                   "research": True, "observations": True, "visible_dev": True},
        "feedback": "aggregate",
        "capabilities": {"image_op": True, "synth": False, "adapt": True, "head": True},
        "budget": {"rounds": 2, "parallel": 2, "queue_limit": 4, "candidate_seconds": 300,
                   "worker_seconds": 20000, "completion_tokens": 100000,
                   "session_tokens": 2000, "explore_turns": 4, "research_turns": 4,
                   "explore_seconds": 60, "research_seconds": 60},
        "research": {"strategy": "global_local", "max_depth": 2, "failure_limit": 2,
                     "explore_slots": [0], "unretrieved_quota": 0},
        "evaluation": {"excluded_collections": []},
    }


def build_fixture(fixture):
    import numpy as np
    import pandas as pd
    from PIL import Image

    for d in ("manifests", "feats", "eval", "images"):
        (fixture / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    frames = {}
    for split, count in (("train", 32), ("dev", 32)):
        records = []
        for i in range(count):
            path = fixture / "images" / f"{split}_{i}.png"
            data = rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)
            # A weak red-channel shift is the only "signal" in the fixture.
            data[:, :, 0] = np.clip(data[:, :, 0].astype(int) // 2 + (i % 2) * 80, 0, 255)
            Image.fromarray(data).save(path)
            records.append(dict(path=str(path), leaf=split, shard=0, idx=i, label=i % 2,
                                generator=f"{split}-fake" if i % 2 else "real", fmt="PNG",
                                width=512, height=512,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        frame = pd.DataFrame(records)
        frames[split] = frame
        frame.to_parquet(fixture / "manifests" / f"split_{split}.parquet", index=False)
        feats = rng.normal(size=(count, 8)).astype("float32")
        meta = {k: frame[k].to_numpy() for k in ("leaf", "generator", "fmt", "width", "height")}
        for view in ("raw", "scale_half"):
            suffix = "" if view == "raw" else "__" + view
            np.savez(fixture / "feats" / f"split_{split}__dinov3_h16{suffix}.npz",
                     F=feats, y=frame.label, ok=np.ones(count, bool), **meta)
    # Two held-out "collections" built by repeating the dev images, so the
    # unchanged >=1000-row support requirement of the paired gate is met.
    held = []
    for k in range(2):
        frame = pd.concat([frames["dev"]] * 32, ignore_index=True)
        frame["l3_benchmark"] = f"fixture{k}"
        frame["idx"] = np.arange(len(frame))
        held.append(frame)
        np.savez(fixture / "eval" / f"xdev_L3-fixture{k}__dinov3_h16.npz",
                 F=np.zeros((len(frame), 8), "float32"), y=frame.label,
                 ok=np.ones(len(frame), bool),
                 **{c: frame[c].to_numpy() for c in ("leaf", "generator", "fmt", "width", "height")})
    pd.concat(held, ignore_index=True).to_parquet(fixture / "eval" / "L3_manifest.parquet", index=False)


def prepare(root):
    from unittest.mock import patch
    from harness.experiment import prepare_workspace

    fixture = root.parent / (root.name + "-inputs")
    build_fixture(fixture)
    spec = smoke_spec(fixture)
    evaluator = {"xdev_dir": str(fixture / "eval"),
                 "contract": "synthetic smoke fixture, never scientific evidence"}
    # No real weights exist to fingerprint; the fixture encoder is fixed in code.
    with patch("harness.experiment.weight_identity",
               return_value={"digest": "smoke-fixture-encoder", "files": {}}):
        prepare_workspace(SOURCE, root, spec, evaluator)
    return spec


def check(root, spec, resumed):
    from harness.research import ResearchStore

    rows = [json.loads(line) for line in
            (root / "logs/evolution_summary.jsonl").read_text().splitlines()]
    planned = spec["budget"]["rounds"] * len(spec["slots"])
    systems = [r["system"] for r in rows]
    assert len(rows) == planned + 1 and len(set(systems)) == len(rows), systems
    assert rows[0]["system"] == "baseline_main_reference", rows[0]
    scored_tiers = {r["tier"] for r in rows[1:] if r.get("ok")}
    failed = [r for r in rows if r.get("outcome") == "failed"]
    if resumed:
        assert all("interrupted proposal retained" in r.get("error", "") for r in failed), failed
    else:
        assert not failed, failed
        assert scored_tiers == {"T0", "T1", "T2"}, rows
    assert not list((root / "logs/jobs").glob("*.lease.json")), "orphaned worker leases"
    store = ResearchStore(root)
    parent = store.get("assignments", "cand_i3002_s1_0")["parent"]
    assert parent == "cand_i3001_s1_0", parent
    return {
        "passed": True,
        "rows": len(rows),
        "scored_tiers": sorted(scored_tiers),
        "outcomes": {r["system"]: r.get("outcome") for r in rows},
        "promoted": [r["system"] for r in rows if r.get("promoted")],
        "question_stream_parent": parent,
        "resume_tested": resumed,
        "interrupted_closed": len(failed) if resumed else 0,
        "scope": "tiny CPU encoder, scripted proposer, synthetic images; no scientific meaning",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=Path("/tmp/forenevolve_smoke"))
    ap.add_argument("--resume-test", action="store_true",
                    help="kill the controller mid-run and resume it")
    ap.add_argument("--force", action="store_true", help="delete an existing --root first")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--controller", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    root = args.root.resolve()

    if args.worker or args.controller:
        sys.path.insert(0, str(root))
        os.chdir(root)
        os.environ.update(RSI_MANIFEST_DIR=str(root / "data/manifests"),
                          RSI_STRICT_TRAIN_ROWS="1", CUDA_VISIBLE_DEVICES="")
        os.environ[FIXTURE_KEY] = "smoke"
        if args.worker:
            raise SystemExit(worker(args.worker))
        controller(root)
        return

    sys.path.insert(0, str(SOURCE))
    if root.exists() and any(root.iterdir()):
        if not args.force:
            raise SystemExit(f"{root} is not empty; pass --force to recreate it")
        shutil.rmtree(root)
        shutil.rmtree(root.parent / (root.name + "-inputs"), ignore_errors=True)
    t0 = time.monotonic()
    print(f"[smoke] preparing fixture workspace at {root}", flush=True)
    spec = prepare(root)
    cmd = [sys.executable, str(HERE), "--root", str(root), "--controller"]
    log_path = root / "logs/smoke_driver.log"
    print(f"[smoke] running controller (log: {log_path})", flush=True)
    with log_path.open("w") as log:
        if args.resume_test:
            first = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            try:
                summary = root / "logs/evolution_summary.jsonl"
                while not (summary.exists() and len(summary.read_text().splitlines()) >= 2):
                    if first.poll() is not None:
                        raise RuntimeError(f"controller exited before interruption; see {log_path}")
                    if time.monotonic() - t0 > args.timeout:
                        raise RuntimeError(f"no commit within {args.timeout}s; see {log_path}")
                    time.sleep(.2)
            finally:
                if first.poll() is None:
                    os.killpg(first.pid, signal.SIGKILL)
                    first.wait()
            print("[smoke] controller killed after first commits; resuming", flush=True)
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                              timeout=args.timeout, start_new_session=True)
    if proc.returncode:
        print(log_path.read_text()[-4000:], file=sys.stderr)
        raise SystemExit(f"[smoke] controller failed (exit {proc.returncode}); see {log_path}")
    report = check(root, spec, args.resume_test)
    report["seconds"] = round(time.monotonic() - t0, 1)
    (root / "logs/smoke_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"[smoke] PASSED in {report['seconds']}s")


if __name__ == "__main__":
    main()
