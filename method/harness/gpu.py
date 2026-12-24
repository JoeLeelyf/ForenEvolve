"""Refuse to start on a card someone else is using.

This collision has now cost three separate runs:

  * every T1 candidate of one night died on a 126 MiB allocation, because
    `harness/t1.py` said `"cuda"` and cuda:0 was serving the proposer;
  * Phase 0 failed all three baselines with a CUDA OOM, because the proposer had
    been moved to GPUs 1-6 while TRAIN_GPUS still said 6,7;
  * a feature extraction died at row 0 on `--gpu 1`, which had just become a
    vLLM card.

Each time the traceback points at whatever allocation happened to be next --
a linear layer, a tensor upload -- so it reads as a harness bug rather than a
scheduling one, and each time it took a while to see that.

The check is against memory actually allocated on the device, not against a
variable that claims which cards are free, because in all three cases the
variable was the thing that was wrong.
"""

from __future__ import annotations

import subprocess


class GPUBusy(RuntimeError):
    """Raised instead of starting work that would OOM a few minutes in."""


def used_mib() -> dict[int, int]:
    """Allocated memory per physical GPU index, from nvidia-smi."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False).stdout
    got: dict[int, int] = {}
    for line in out.strip().splitlines():
        try:
            i, m = line.split(",")
            got[int(i)] = int(m)
        except ValueError:
            continue
    return got


def assert_free(gpu: int, threshold_mib: int = 2000, what: str = "this job") -> None:
    """Raise unless physical GPU ``gpu`` is essentially idle.

    ``threshold_mib`` is well above driver overhead and well below anything a
    real workload holds -- a vLLM replica sits at ~74 GiB, an extraction at ~4.
    """
    used = used_mib()
    if gpu not in used:
        return  # no nvidia-smi, or no such card; let the real error speak
    if used[gpu] >= threshold_mib:
        free = [i for i, m in sorted(used.items()) if m < threshold_mib]
        raise GPUBusy(
            f"GPU {gpu} already holds {used[gpu]} MiB, so {what} would contend "
            f"with it and most likely die on an allocation several minutes in. "
            f"Free cards right now: {free or 'none'}."
        )
