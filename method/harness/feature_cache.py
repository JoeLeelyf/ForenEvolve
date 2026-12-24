"""Bounded, evaluator-private cache of full per-view arrays and validity masks.

Model keys are hashes of actual adapter tensors, not candidate names. Row masks
are stored before intersections so one view cannot change another's cohort.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".scratch" / "t2-feature-cache"
MAX_BYTES = 16 * 2**30


def checkpoint_revision(backbone, h):
    """Fold the *loaded* backbone's checkpoint mtimes into a cache key.

    This used to read `os.environ["DINOV3_HUGE"]` unconditionally, on a path
    every backbone takes. Two costs, both measured. A run whose worker
    environment does not export that variable dies with `KeyError:
    'DINOV3_HUGE'` after the wall time it already spent -- the rn50 ablation
    lost cand_i3010 and 800 worker-seconds that way. And for any backbone other
    than DINOv3-H+, the bytes being hashed belong to a checkpoint the run never
    loads: edit the resnet50 .pth in place and the key does not move, so the
    stale features are served as if they were the new ones.

    `weights.digest` in the frozen experiment already pins the content. What
    this adds is mtime sensitivity, which only catches an in-place edit made
    after the freeze -- so an unresolvable location is skipped rather than
    raised. A run without a frozen experiment keeps the weaker key it always
    had, which is the pre-freeze prepare path and has no results to protect.
    """
    from harness.experiment import BACKBONE_WEIGHT_ENV
    location = os.environ.get(BACKBONE_WEIGHT_ENV.get(backbone, ""), "")
    if not location:
        return
    root = Path(location)
    paths = [root] if root.is_file() else sorted(root.glob("*"))
    for path in paths:
        st = path.stat()
        h.update(f"{path.name}:{st.st_size}:{st.st_mtime_ns}".encode())


def adapter_identity(bb, peft=None):
    h = hashlib.sha256(bb.name.encode())
    frozen = ROOT / ".runtime/experiment.json"
    if frozen.exists():
        import json
        identity = json.loads(frozen.read_text())
        h.update(identity["weights"]["digest"].encode())
        h.update(identity["release"]["digest"].encode())
    # Include the extraction implementation and the base checkpoint revision.
    for name in ("t2.py", "features.py", "t1.py", "mds.py", "pixel_cache.py"):
        h.update((ROOT / "harness" / name).read_bytes())
    import torch
    import PIL
    h.update(f"{torch.__version__}:{torch.version.cuda}:{PIL.__version__}".encode())
    checkpoint_revision(bb.name, h)
    from peft import get_peft_model_state_dict
    state = get_peft_model_state_dict(peft) if peft is not None else {}
    h.update(b"adapted" if peft is not None else b"frozen")
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().view(-1).view(__import__("torch").uint8).numpy().tobytes())
    return h.hexdigest()


def manifest_key(manifest):
    import pandas as pd
    # The manifest includes row addresses, order and metadata. Input datasets
    # are immutable during a run; caches are not portable to a changed corpus.
    return hashlib.sha256(pd.util.hash_pandas_object(manifest, index=True).values.tobytes()).hexdigest()


@contextmanager
def locked():
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / ".lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def key(model, manifest, view, variant):
    return hashlib.sha256(f"{model}:{manifest}:{view}:{variant}".encode()).hexdigest()


def load(cache_key):
    with locked():
        path = CACHE / (cache_key + ".npz")
        if not path.exists():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                result = (data["features"], data["valid"], data["labels"])
            os.utime(path, None)
            return result
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            return None


def save(cache_key, features, valid, labels):
    size = features.nbytes + valid.nbytes + labels.nbytes + 4096
    if size > MAX_BYTES:
        return
    with locked():
        files = sorted(CACHE.glob("*.npz"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        while files and total + size > MAX_BYTES:
            victim = files.pop(0)
            total -= victim.stat().st_size
            victim.unlink()
        path = CACHE / (cache_key + ".npz")
        temp = CACHE / (cache_key + ".tmp")
        with temp.open("wb") as fh:
            np.savez(fh, features=features, valid=valid, labels=labels)
        os.replace(temp, path)
