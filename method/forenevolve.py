"""ForenEvolve command line.

    forenevolve check                         environment + inputs report
    forenevolve smoke [--resume-test]         CPU end-to-end loop on a synthetic fixture
    forenevolve prepare SPEC --destination WS [--evaluator-config EVAL]
    forenevolve run --workspace WS [--gpus 0,1]

`prepare` freezes an experiment identity (code, data, weights, knowledge,
evaluator) into a fresh workspace; `run` starts the controller *inside* that
workspace, from the frozen copy of the code rather than from this checkout.
Also usable without installation as ``python method/forenevolve.py ...``.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CORE_MODULES = (
    "harness.experiment", "harness.inner_loop", "harness.evaluate", "harness.gates",
    "harness.features", "harness.t1", "harness.t2", "harness.research",
    "harness.knowledge", "harness.process_queue", "harness.preflight",
    "proposer.qwen_proposer", "proposer.tools", "programs.detector_program",
    "programs.baseline_linear_probe", "research_harness",
)
THIRD_PARTY = ("torch", "numpy", "pandas", "pyarrow", "PIL", "sklearn", "scipy",
               "transformers", "peft", "openai", "zstandard")
OPTIONAL = {"diffusers": "vae_rec view (SD2.1 VAE reconstruction)"}
ENV = {
    "DINOV3_HUGE": "DINOv3-ViT-H+/16 checkpoint directory (required by prepare)",
    "MDS_AIGI_ROOT": "raw train/dev images in MDS shards (evaluation re-extracts dev for every tier)",
    "SD21_VAE": "SD2.1 VAE directory (only if a spec uses the vae_rec view)",
    "PROPOSER_API_KEY": "proposer endpoint key (name set by spec.proposers[].api_key_env)",
}


def _here_on_path() -> None:
    if not (ROOT / "harness").is_dir():
        raise SystemExit("forenevolve must run from its source tree: install with "
                         "`pip install -e method`, or call `python method/forenevolve.py`")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def cmd_check(args) -> int:
    _here_on_path()
    ok = True
    print(f"source tree   {ROOT}")
    print(f"python        {sys.version.split()[0]} ({sys.executable})")
    print("\n[third-party]")
    for name in THIRD_PARTY:
        try:
            mod = importlib.import_module(name)
            print(f"  ok   {name:14s} {getattr(mod, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  MISS {name:14s} {type(exc).__name__}: {exc}")
    for name, why in OPTIONAL.items():
        try:
            importlib.import_module(name)
            print(f"  ok   {name:14s} (optional: {why})")
        except Exception:  # noqa: BLE001
            print(f"  --   {name:14s} (optional: {why})")
    print("\n[method modules]")
    for name in CORE_MODULES:
        try:
            importlib.import_module(name)
            print(f"  ok   {name}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
    print("\n[system]")
    try:
        import torch
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        print(f"  {'ok' if n else '--'}   CUDA devices: {n} (none is fine for `smoke`)")
    except Exception:  # noqa: BLE001
        pass
    bwrap = shutil.which("bwrap")
    print(f"  {'ok' if bwrap else '--'}   bubblewrap: {bwrap or 'missing — the proposer run_python tool refuses to run without it'}")
    print("\n[inputs for a real run]")
    for key, why in ENV.items():
        val = os.environ.get(key)
        state = "set " if val else "--  "
        print(f"  {state} {key:18s} {why}")
    kb = ROOT / "knowledge" / "literature"
    n_kb = len(list(kb.glob("*.md"))) if kb.is_dir() else 0
    print(f"  {'ok  ' if n_kb else '--  '} knowledge/literature  {n_kb} entries "
          "(optional; empty is valid with policy.literature=false)")
    print("\n" + ("environment OK — try `forenevolve smoke`" if ok else
                  "missing packages: pip install -e method"))
    return 0 if ok else 1


def cmd_smoke(args) -> int:
    cmd = [sys.executable, str(ROOT / "scripts" / "smoke.py"), "--root", str(args.root)]
    if args.resume_test:
        cmd.append("--resume-test")
    if args.force:
        cmd.append("--force")
    return subprocess.call(cmd)


def cmd_prepare(args) -> int:
    _here_on_path()
    from harness.experiment import prepare_workspace
    spec = json.loads(Path(args.spec).read_text())
    evaluator = json.loads(Path(args.evaluator_config).read_text()) if args.evaluator_config else {}
    result = prepare_workspace(ROOT, Path(args.destination), spec, evaluator)
    print(json.dumps({"experiment_id": result["experiment_id"],
                      "destination": str(Path(args.destination).resolve())}, indent=2))
    print(f"\nnext: forenevolve run --workspace {args.destination} --gpus 0")
    return 0


def cmd_run(args) -> int:
    ws = Path(args.workspace).resolve()
    if not (ws / ".runtime" / "experiment.json").is_file():
        raise SystemExit(f"{ws} is not a prepared workspace; run `forenevolve prepare` first")
    env = {**os.environ, "PYTHONPATH": str(ws) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    # The frozen copy of the controller, never this checkout: the workspace's
    # code digest is what the experiment identity was computed over.
    return subprocess.call([sys.executable, "-u", str(ws / "research_harness.py"),
                            "--gpus", args.gpus], cwd=ws, env=env)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="forenevolve", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="report environment and missing inputs").set_defaults(fn=cmd_check)
    s = sub.add_parser("smoke", help="CPU end-to-end loop on a synthetic fixture (no GPU/LLM/data)")
    s.add_argument("--root", type=Path, default=Path("/tmp/forenevolve_smoke"))
    s.add_argument("--resume-test", action="store_true")
    s.add_argument("--force", action="store_true", help="recreate --root if it exists")
    s.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("prepare", help="freeze an experiment into a new workspace")
    p.add_argument("spec")
    p.add_argument("--destination", required=True)
    p.add_argument("--evaluator-config")
    p.set_defaults(fn=cmd_prepare)
    r = sub.add_parser("run", help="start the controller inside a prepared workspace")
    r.add_argument("--workspace", required=True)
    r.add_argument("--gpus", default="0")
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
