"""Reader for the MosaicML-streaming (MDS) shards holding the AIGI corpus.

Ported from ``RSI-AIGCD/artifacts/aigi-infra-audit-20260910/mds_reader.py``,
which was verified end-to-end on 2026-09-10 against the openfake and genimage
leaves. The byte-layout logic is kept identical to that version — only lifetime
management (explicit ``close``) and typing were added.

Layout of one shard file:

    [0:4]                     uint32  number of samples
    [4 : 4+4*(n+1)]           uint32  sample offsets (n+1 of them)
    [offset[i] : offset[i+1]] one sample's columns, concatenated

Variable-width columns are length-prefixed with a uint32; fixed-width columns
take their size from ``column_sizes`` in index.json.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import zstandard as zstd


def load_index(leaf: str) -> dict[str, Any]:
    """Read a leaf's index.json (one entry per shard)."""
    with open(os.path.join(leaf, "index.json")) as f:
        return json.load(f)


def iter_leaves(root: str) -> list[str]:
    """Every directory under `root` that holds an index.json, sorted."""
    import glob

    return sorted(
        {os.path.dirname(p) for p in glob.glob(f"{root}/**/index.json", recursive=True)}
    )


class ShardReader:
    """Random access to the samples of a single shard.

    Prefers the uncompressed ``raw_data`` file and falls back to decompressing
    ``zip_data`` into memory. Instances hold an open file handle, so callers
    that cycle through many shards should ``close()`` or use them as a context
    manager.
    """

    def __init__(self, leaf: str, shard_info: dict[str, Any]):
        self.leaf = leaf
        self.si = shard_info
        self.cols = shard_info["column_names"]
        self.enc = shard_info["column_encodings"]
        self.sizes = shard_info["column_sizes"]

        raw = os.path.join(leaf, shard_info["raw_data"]["basename"])
        if os.path.exists(raw):
            self.fp = open(raw, "rb")
            self.buf: bytes | None = None
        else:
            zp = os.path.join(leaf, shard_info["zip_data"]["basename"])
            with open(zp, "rb") as f:
                payload = f.read()
            self.buf = zstd.ZstdDecompressor().decompress(
                payload, max_output_size=shard_info["raw_data"]["bytes"] + 1024
            )
            self.fp = None

    def __enter__(self) -> "ShardReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self.fp is not None:
            self.fp.close()
            self.fp = None
        self.buf = None

    def _read(self, a: int, b: int) -> bytes:
        if self.buf is not None:
            return self.buf[a:b]
        assert self.fp is not None, "reader is closed"
        self.fp.seek(a)
        return self.fp.read(b - a)

    def n(self) -> int:
        """Number of samples in this shard."""
        return int(np.frombuffer(self._read(0, 4), np.uint32)[0])

    def sample(self, idx: int) -> dict[str, Any]:
        """Decode one sample into a dict keyed by column name."""
        pair = self._read((1 + idx) * 4, (1 + idx) * 4 + 8)
        begin, end = np.frombuffer(pair, np.uint32)
        data = self._read(int(begin), int(end))

        sizes: list[int] = []
        i = 0
        for s in self.sizes:
            if s:
                sizes.append(s)
            else:
                sz = int(np.frombuffer(data[i : i + 4], np.uint32)[0])
                sizes.append(sz)
                i += 4

        out: dict[str, Any] = {}
        for k, e, s in zip(self.cols, self.enc, sizes):
            v = data[i : i + s]
            i += s
            if e == "str":
                out[k] = v.decode("utf-8")
            elif e == "int":
                out[k] = int(np.frombuffer(v, np.int64)[0])
            else:
                out[k] = v
        return out
