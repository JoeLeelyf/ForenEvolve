"""CPU prototypes in a read-only, networkless mount/PID namespace.

Only explicit libraries, source and public feature caches are mounted. No
host home, process table, credentials or evaluator datasets are inherited.
"""
from pathlib import Path
import os
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run_python(code, timeout=120):
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap is required; refusing unsandboxed execution")
    with tempfile.TemporaryDirectory(prefix="rsi-prototype-") as scratch:
        script = Path(scratch, "prototype.py")
        script.write_text(code)
        cmd = ["bwrap", "--die-with-parent", "--unshare-all", "--new-session",
               "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev",
               "--tmpfs", "/tmp"]
        mounts = ["/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache",
                  str(Path(sys.executable).resolve().parents[1]),
                  sys.prefix, sys.base_prefix]
        from harness.session import experiment, program_names
        exp = experiment()
        overlays = [p for p in os.environ.get("PYTHONPATH", "").split(":")
                    if p and Path(p).resolve() != ROOT]
        if exp:
            overlays = [p for p in overlays if p.endswith(("runtime/python-overlay", "envs/detector-overlay"))]
        mounts += overlays
        if not exp:
            mounts += [str(ROOT / p) for p in ("programs", "harness", "knowledge", "data/feats")]
        for p in dict.fromkeys(mounts):
            if Path(p).exists():
                cmd += ["--ro-bind", p, p]
        if exp:
            public = Path(scratch, "public")
            (public / "programs").mkdir(parents=True)
            (public / "data/feats").mkdir(parents=True)
            for name in program_names() | {"__init__"}:
                path = ROOT / "programs" / (name + ".py")
                if path.is_file():
                    shutil.copyfile(path, public / "programs" / path.name)
            for path in (ROOT / "data/feats").glob("*.npz"):
                if path.name.startswith("split_train__") or (exp["spec"]["policy"]["visible_dev"] and path.name.startswith("split_dev__")):
                    cmd += ["--ro-bind", str(path), str(ROOT / "data/feats" / path.name)]
            cmd += ["--ro-bind", str(public / "programs"), str(ROOT / "programs"),
                    "--ro-bind", str(ROOT / ".public/harness"), str(ROOT / "harness")]
            if exp["spec"]["policy"]["literature"]:
                cmd += ["--ro-bind", str(ROOT / "knowledge/literature"), str(ROOT / "knowledge/literature")]
        cmd += ["--ro-bind", str(script), "/tmp/prototype.py", "--chdir", str(ROOT),
                "--", sys.executable, "-B", "/tmp/prototype.py"]
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp",
               "USER": "rsi-prototype", "LOGNAME": "rsi-prototype",
               "PYTHONPATH": str(ROOT) + ":" + ":".join(overlays),
               "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": "",
               "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
               "MKL_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1"}
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=min(max(timeout, 1), 300))
        except BaseException:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
