"""Bounded CPU crop cache shared across adapted backbones.

Full-resolution re-encoding (especially WebP) is CPU-heavy and independent of
LoRA weights. Cache exact uint8 crops after that operation, before GPU views.
Only the built-in deterministic image path is eligible.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".scratch" / "t2-pixel-cache"
MAX_BYTES = 32 * 2**30


class CachedPixels(Dataset):
    def __init__(self, source, directory, shape, complete):
        self.source, self.directory, self.complete = source, directory, complete
        mode = "r" if complete else "w+"
        self.pixels = np.memmap(directory / "pixels", dtype=np.uint8, mode=mode, shape=shape)
        self.valid = np.memmap(directory / "valid", dtype=np.uint8, mode=mode, shape=(shape[0],))
        if not complete:
            self.valid[:] = 255

    def __len__(self):
        return len(self.source)

    def __getitem__(self, i):
        if self.complete:
            x = torch.from_numpy(np.array(self.pixels[i])).float().div_(255)
            return x, int(self.source.rows.iloc[i]["label"]), int(self.valid[i])
        x, y, ok = self.source[i]
        encoded = x.mul(255).round().to(torch.uint8)
        if not torch.equal(encoded.float().div(255), x):
            raise ValueError("pixel cache input is not an exact uint8 crop")
        self.pixels[i] = encoded.numpy()
        self.valid[i] = ok
        return x, y, ok

    def publish(self):
        if not self.complete:
            if np.any(self.valid == 255):
                raise ValueError("refusing to publish an incomplete pixel cache")
            self.pixels.flush()
            self.valid.flush()
            (self.directory / "complete").touch()


@contextmanager
def dataset(source, manifest, crop, variant, downscale, resize_short):
    from harness.feature_cache import manifest_key
    import PIL
    h = hashlib.sha256(json.dumps([manifest_key(manifest), crop, variant, downscale,
                                  resize_short, PIL.__version__]).encode())
    for name in ("features.py", "t1.py", "pixel_cache.py"):
        h.update((ROOT / "harness" / name).read_bytes())
    key = h.hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    directory = CACHE / key
    required = len(source) * (3 * crop * crop + 1)
    with (CACHE / (key + ".lock")).open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX)
        complete = (directory / "complete").exists()
        allowed = True
        if not complete:
            with (CACHE / ".allocation.lock").open("a") as alloc:
                fcntl.flock(alloc, fcntl.LOCK_EX)
                entries = sorted((p for p in CACHE.iterdir() if p.is_dir() and p != directory),
                                 key=lambda p: p.stat().st_mtime)
                sizes = {p: sum(f.stat().st_size for f in p.iterdir() if f.is_file()) for p in entries}
                used = sum(sizes.values())
                for victim in entries:
                    if used + required <= MAX_BYTES:
                        break
                    with (CACHE / (victim.name + ".lock")).open("a") as vf:
                        try:
                            fcntl.flock(vf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        shutil.rmtree(victim)
                        used -= sizes[victim]
                allowed = used + required <= MAX_BYTES
                if allowed:
                    directory.mkdir(exist_ok=True)
                    # Reserve the full size before releasing the allocation lock.
                    for filename, size in (("pixels", required-len(source)), ("valid", len(source))):
                        with (directory / filename).open("wb") as fh:
                            fh.truncate(size)
        if not allowed:
            yield source
            return
        ds = CachedPixels(source, directory, (len(source), 3, crop, crop), complete)
        print(f"  [pixels] {'hit' if complete else 'build'} variant={variant} n={len(source)}", flush=True)
        try:
            yield ds
            ds.publish()
            os.utime(directory, None)
        finally:
            del ds
