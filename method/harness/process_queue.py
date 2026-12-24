"""Bounded GPU workers with content-addressed recovery and hard deadlines."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

PROTOCOL = "full-tier-v1"


def process_start(pid):
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def reap_previous_job(lease, spec_path):
    if not lease.exists():
        return
    saved = json.loads(lease.read_text())
    pid = saved["pid"]
    try:
        if process_start(pid) != saved["start"]:
            return
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if str(spec_path).encode() not in argv or os.getpgid(pid) != pid:
            raise RuntimeError("stale worker lease identity does not match")
        os.killpg(pid, signal.SIGKILL)
    except (FileNotFoundError, ProcessLookupError):
        pass
    finally:
        lease.unlink(missing_ok=True)


class ScoringPool:
    """A persistent queue shared by current and prefetched proposal batches."""

    def __init__(self, cards, run_dir, interrupted=lambda: False):
        self.cards = queue.Queue()
        for card in dict.fromkeys(cards):
            self.cards.put(card)
        self.pool = ThreadPoolExecutor(max_workers=self.cards.qsize())
        self.run_dir, self.interrupted = run_dir, interrupted
        self.futures, self.lock = {}, threading.Lock()

    def submit(self, spec):
        key = job_key(spec)
        with self.lock:
            if key not in self.futures:
                self.futures[key] = self.pool.submit(self._one, spec, time.monotonic())
            return self.futures[key]

    def _one(self, spec, submitted):
        gpu = self.cards.get()
        try:
            wait = time.monotonic() - submitted
            results = list(run_queue([spec], [gpu], self.run_dir, interrupted=self.interrupted))
            payload = results[0][1] if results else {"ok": False, "error": "interrupted"}
            payload["queue_wait_seconds"] = round(wait, 3)
            return payload
        finally:
            self.cards.put(gpu)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        json.dump(value, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def job_key(spec):
    stable = {k: v for k, v in spec.items()
              if k not in {"gpu", "out", "t0", "job_id", "source_sha256"}}
    stable["protocol"] = PROTOCOL
    source = Path(spec["root"], "programs", spec["name"] + ".py").read_bytes()
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode() + source).hexdigest()[:24]


def run_queue(specs, cards, run_dir, *, interrupted=lambda: False,
              command=None, poll_seconds=1.0):
    """Yield completed jobs; a card is returned only after its process exits."""
    cards = list(dict.fromkeys(cards))
    if not cards:
        raise ValueError("at least one GPU is required")
    jobs = Path(run_dir) / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    pending = list(specs)
    active = {}
    try:
        while pending or active:
            if interrupted():
                return
            while pending and cards:
                spec = dict(pending.pop(0))
                key = job_key(spec)
                sf = jobs / (key + ".spec.json")
                lease = jobs / (key + ".lease.json")
                reap_previous_job(lease, sf)
                out = jobs / (key + ".result.json")
                if out.exists():
                    payload = json.loads(out.read_text())
                    if payload.get("job_id") == key:
                        yield spec["name"], payload
                        continue
                gpu = cards.pop(0)
                spec.update(gpu=gpu, out=str(out), t0=time.time(), job_id=key)
                source = Path(spec["root"], "programs", spec["name"] + ".py").read_bytes()
                spec["source_sha256"] = hashlib.sha256(source).hexdigest()
                atomic_json(sf, spec)
                log = (jobs / (key + ".log")).open("a")
                cmd = command(spec, sf) if command else [
                    sys.executable, "-u", str(Path(spec["root"], "scripts/score_one.py")), str(sf)]
                worker_env = dict(os.environ)
                for variable in list(worker_env):
                    if any(word in variable.upper() for word in ("API_KEY", "TOKEN", "PASSWORD", "SECRET")) or variable.startswith("RSI_REMOTE_KEY") or variable in {"RSI_LOCAL_KEY", "RSI_PROPOSER_ENDPOINTS"}:
                        worker_env.pop(variable)
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True, env=worker_env)
                atomic_json(lease, {"pid": proc.pid, "start": process_start(proc.pid)})
                log.close()
                active[proc.pid] = (proc, spec, time.monotonic())
                print(f"  [queue] start {spec['name']} gpu={gpu} job={key}", flush=True)
            for pid, (proc, spec, started) in list(active.items()):
                timeout = time.monotonic() - started > spec["wall_limit"]
                if timeout and proc.poll() is None:
                    os.killpg(pid, signal.SIGKILL)
                    proc.wait()
                if proc.poll() is None:
                    continue
                # Also reap forked descendants on normal exit.
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                path = Path(spec["out"])
                payload = None
                if not timeout and path.exists():
                    try:
                        payload = json.loads(path.read_text())
                    except (ValueError, OSError):
                        pass
                if not payload or payload.get("job_id") != spec["job_id"]:
                    payload = {"ok": False, "record": None, "job_id": spec["job_id"],
                               "error": "hard wall timeout" if timeout else f"worker exit {proc.returncode}"}
                    atomic_json(path, payload)
                payload.setdefault("wall", round(time.monotonic() - started, 3))
                cards.append(spec["gpu"])
                (jobs / (spec["job_id"] + ".lease.json")).unlink(missing_ok=True)
                del active[pid]
                print(f"  [queue] done {spec['name']} gpu={spec['gpu']} ok={payload.get('ok')}", flush=True)
                yield spec["name"], payload
            if active:
                time.sleep(poll_seconds)
    finally:
        for pid, (proc, _, _) in active.items():
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
