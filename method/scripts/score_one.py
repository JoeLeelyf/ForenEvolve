"""Score one candidate in its own process, on its own GPU.

The outer loop scored candidates in a plain `for` loop, so a T2 candidate held
one card for forty minutes while the other three sat idle. Wall clock per
iteration was the sum of the candidates; it ought to be the maximum.

Parallelising inside the parent would need `Workspace._cache` and
`FeatureBundle._gpu` to be thread-safe, and both are mutable dicts keyed by
(device, view) that every candidate writes to. A process boundary is the
cheaper fix: each candidate loads its own workspace on its own card, and the
only thing crossing back is the serialised `RunRecord`.

Isolation is by `CUDA_VISIBLE_DEVICES`, set before any CUDA call, so
`pick_device()` -- which reads `TRAIN_GPUS` -- still resolves to a card this
process owns. Setting `TRAIN_GPUS` to the local index 0 is what makes it pick
the right one, since inside the process the assigned card is the only one
visible.

Invoked as:  python -u scripts/score_one.py <json-args-file>
Writes:      <out>  -- {"record": <RunRecord.to_dict()>, "error": <traceback>}
"""
from __future__ import annotations

import json
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_program_snapshot(root, name, state_dir, expected_sha=None):
    import importlib.util
    import tempfile
    if not name.isidentifier():
        raise ValueError("invalid program identifier")
    source = Path(root, "programs", name + ".py").read_bytes()
    if expected_sha and hashlib.sha256(source).hexdigest() != expected_sha:
        raise ValueError("candidate source changed after scheduling")
    snapshots = Path(state_dir).parent / "program_snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    path = snapshots / (name + ".py")
    with tempfile.NamedTemporaryFile(dir=snapshots, prefix=name + ".", delete=False) as temp:
        temp.write(source)
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)
    module_name = f"programs.{name}"
    mod = sys.modules.get(module_name)
    if mod is None:
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        mod = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = mod
        # Execute the captured bytes: another worker cannot truncate the bytes
        # being compiled, and imported API/base-class identities stay stable.
        exec(compile(source, str(path), "exec"), mod.__dict__)
    cls = getattr(mod, "PROGRAM", None)
    if cls is None:
        raise ImportError(f"programs.{name} does not set PROGRAM")
    return cls


def main() -> int:
    spec = json.load(open(sys.argv[1]))
    gpu = int(spec["gpu"])
    # Before torch is imported anywhere. `TRAIN_GPUS=0` is not a lie about the
    # physical card -- inside this process the assigned card is index 0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["TRAIN_GPUS"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    os.chdir(spec["root"])
    out_path = spec["out"]

    def write(payload: dict) -> None:
        payload["job_id"] = spec.get("job_id")
        tmp = out_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh)
        os.replace(tmp, out_path)

    try:
        import torch
        torch.use_deterministic_algorithms(True)
        from harness.inner_loop import Workspace, run_candidate

        # Imported here rather than from meta_harness: that module pulls in
        # QwenProposer and the proposer tool registry at import time, which
        # cost several seconds per worker and opened vLLM client state that
        # this process has no use for. `settle()` -- the one thing in it that
        # writes shared state -- stays in the parent, because concurrent
        # workers appending to the knowledge base would race.
        def load_program(name: str):
            return load_program_snapshot(spec["root"], name, spec["state_dir"],
                                         spec.get("source_sha256") if name == spec["name"] else None)

        ws = Workspace.load(spec["backbone"], xdev_dir=spec.get("xdev_dir") or None,
                            warm=False, excluded_collections=tuple(
                                (spec.get("experiment_spec") or {}).get("evaluation", {}).get("excluded_collections", [])),
                            robustness_manifest=spec.get("robustness_manifest", ""))
        cls = load_program(spec["name"])
        if spec.get("require_tier") and getattr(cls, "tier", "T0") != spec["require_tier"]:
            raise ValueError(f"wrong tier: this run requires {spec['require_tier']}")
        if getattr(cls, "tier", "T0") not in spec.get("allowed_tiers", ["T0", "T1", "T2"]):
            raise ValueError("candidate tier is not allowed in this run")
        baseline_cls = (load_program(spec["baseline"]) if spec.get("baseline")
                        else None)
        preflight = None
        if spec.get("experiment_spec") and not spec.get("make_reference") and not spec.get("preflight_done"):
            from harness.preflight import candidate_preflight
            preflight = candidate_preflight(cls, ws, spec["experiment_spec"])
        if spec.get("preflight_only"):
            write({"record": None, "ok": True, "preflight": preflight,
                   "wall": round(time.time() - float(spec["t0"]), 1)})
            return 0

        # Dedup is disabled here on purpose. `seen_fingerprints` compares a
        # candidate's score vector against every earlier one, which is a shared
        # structure the parent owns; a worker that read a private copy would
        # call duplicates by a different rule depending on which candidates
        # happened to finish first. The parent re-applies it after collecting
        # results, in candidate order, so the verdict does not depend on
        # scheduling.
        rec = run_candidate(
            spec["name"], cls, ws,
            baseline_cls=baseline_cls,
            seen_fingerprints=None,
            t1_limit=int(spec.get("t1_limit", 0)),
            state_dir=spec.get("state_dir", ""),
            reference_dir=spec.get("reference_dir", ""),
            make_reference=spec.get("make_reference", False),
            common_eval=spec.get("common_eval", False),
            seed=int(spec.get("seed", 0)),
            feedback_collections=tuple(
                (spec.get("experiment_spec") or {})
                .get("evaluation", {}).get("feedback_collections", [])),
        )
        write({"record": rec.to_dict(), "ok": True,
               "preflight": preflight,
               "wall": round(time.time() - float(spec["t0"]), 1)})
    except Exception:
        # Written, not raised: the parent is waiting on a file, and a worker
        # that dies silently would leave the iteration blocked until timeout.
        write({"record": None, "ok": False,
               "error": traceback.format_exc(limit=8)[-2000:],
               "wall": round(time.time() - float(spec["t0"]), 1)})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
