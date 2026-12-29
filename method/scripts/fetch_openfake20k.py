#!/usr/bin/env python3
"""Rebuild OpenFake-20K, the training and dev images behind the released detector, from public OpenFake.

The repository ships identities, not images: data/openfake20k/split_{train,dev}.parquet list every
image by the SHA-256 of its encoded bytes, with its label, generator and (where the upstream record
kept one) its original file name. This script scans a local copy of the public dataset's parquet
files, keeps every image whose bytes hash to a listed identity, writes it to <out>/images/, and
writes manifests whose `path` column points at those files -- the form the harness and
scripts/retrain_release.py read.

    # train groups 00000-00015 hold every OpenFake-20K image (304 files, about 1.5 TB)
    hf download ComplexDataLab/OpenFake --repo-type dataset --revision v2.1 \
        --include 'core/train-000[0-1][0-9]-of-00032-*' --local-dir /data/openfake_hf
    python method/scripts/fetch_openfake20k.py --hf-dir /data/openfake_hf --out /data/openfake20k

Which images can still be found depends on the dataset revision. We built OpenFake-20K before the
OpenFake v2 repair (September 2026), which removed the nano-banana generator and blank images; 101
of our 20,000 training images are nano-banana, so a rebuild from v2.x finds at most about 19,900
training rows (dev is unaffected). Pass --allow-partial here and to retrain_release.py to train on
what was found. We have not run this scan against the public files ourselves.

Matching is by content, not by position: the public dataset has been re-uploaded several times, and
row order and file sharding are not stable across revisions. Every image is re-hashed after it is
written, so a manifest only ever points at bytes identical to the ones we trained on.

The scan is resumable. Each finished parquet file is recorded in <out>/progress.json and skipped on
rerun, and the scan stops as soon as every identity has been found. <out>/coverage.json reports how
many listed images were found; missing ones are listed in <out>/missing_<split>.csv. Without
--allow-partial, an incomplete rebuild writes no manifests and exits with status 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

IDS_DEFAULT = Path(__file__).resolve().parents[1] / "data" / "openfake20k"
SPLITS = ("train", "dev")

_WANTED: frozenset = frozenset()
_IMAGE_DIR = Path(".")


def _init(wanted, image_dir) -> None:
    global _WANTED, _IMAGE_DIR
    _WANTED = frozenset(wanted)
    _IMAGE_DIR = Path(image_dir)


def _blobs(column):
    """Encoded bytes and source file names from one image column.

    `datasets` stores its Image feature as struct<bytes, path>; a plain binary column is accepted too.
    """
    if pa.types.is_struct(column.type):
        names = [column.type.field(i).name for i in range(column.type.num_fields)]
        if "bytes" not in names:
            raise TypeError(f"image struct has no 'bytes' field: {names}")
        blobs = column.field(names.index("bytes")).to_pylist()
        paths = (column.field(names.index("path")).to_pylist() if "path" in names
                 else [None] * len(blobs))
        return blobs, paths
    if pa.types.is_binary(column.type) or pa.types.is_large_binary(column.type):
        blobs = column.to_pylist()
        return blobs, [None] * len(blobs)
    raise TypeError(f"unsupported image column type {column.type}")


def _store(digest: str, raw: bytes) -> None:
    dest = _IMAGE_DIR / f"{digest}.jpg"  # every OpenFake-20K image is a JPEG
    if dest.exists() and dest.stat().st_size == len(raw):
        return
    tmp = dest.with_name(f".{digest}.{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, dest)


def _scan(path, image_column: str, batch_rows: int):
    pf = pq.ParquetFile(path)
    if image_column not in pf.schema_arrow.names:
        raise KeyError(f"{path}: no column {image_column!r} (columns: {pf.schema_arrow.names})")
    rows, found = 0, {}
    for batch in pf.iter_batches(columns=[image_column], batch_size=batch_rows):
        blobs, names = _blobs(batch.column(0))
        rows += len(blobs)
        for raw, name in zip(blobs, names):
            if not raw:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest in _WANTED and digest not in found:
                _store(digest, raw)
                found[digest] = name
    return str(path), rows, found


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def load_identities(ids_dir: Path) -> dict:
    ids = {}
    for split in SPLITS:
        df = pd.read_parquet(ids_dir / f"split_{split}.parquet")
        if not df["sha256"].astype(str).str.fullmatch("[0-9a-f]{64}").all():
            raise ValueError(f"{ids_dir}/split_{split}.parquet has invalid sha256 values")
        ids[split] = df
    return ids


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", type=Path, required=True,
                    help="local copy of the OpenFake dataset (searched recursively for --pattern)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", type=Path, default=IDS_DEFAULT, help="directory with split_{train,dev}.parquet identities")
    ap.add_argument("--pattern", default="train-*.parquet")
    ap.add_argument("--image-column", default="image")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-rows", type=int, default=256)
    ap.add_argument("--allow-partial", action="store_true",
                    help="write manifests for the images found even if some are missing")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    ids = load_identities(args.ids)
    wanted = frozenset(pd.concat([df["sha256"] for df in ids.values()]).astype(str))
    out, img, man = args.out, args.out / "images", args.out / "manifests"
    img.mkdir(parents=True, exist_ok=True)
    man.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in args.hf_dir.rglob(args.pattern) if p.is_file())
    if not files:
        print(f"no files matching {args.pattern!r} under {args.hf_dir}", file=sys.stderr)
        return 1
    progress_file = out / "progress.json"
    progress = (json.loads(progress_file.read_text()) if progress_file.exists()
                else {"scanned": {}, "found": {}})
    found = progress["found"]

    def rel(p) -> str:
        return str(Path(p).relative_to(args.hf_dir))

    def record(path, rows, hits) -> None:
        progress["scanned"][rel(path)] = rows
        for digest, name in hits.items():
            found.setdefault(digest, name)
        _write_json(progress_file, progress)
        print(f"  [{len(progress['scanned'])}/{len(files)}] {rel(path)}: {rows} rows, +{len(hits)} "
              f"(found {len(wanted & set(found))}/{len(wanted)})", flush=True)

    todo = [p for p in files if rel(p) not in progress["scanned"]]
    print(f"{len(wanted)} identities; {len(files)} files, {len(files) - len(todo)} already scanned", flush=True)
    if todo and not wanted <= set(found):
        if args.workers <= 1:
            _init(wanted, img)
            for p in todo:
                record(*_scan(p, args.image_column, args.batch_rows))
                if wanted <= set(found):
                    break
        else:
            with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(wanted, str(img))) as ex:
                futures = [ex.submit(_scan, p, args.image_column, args.batch_rows) for p in todo]
                for fut in as_completed(futures):
                    record(*fut.result())
                    if wanted <= set(found):
                        ex.shutdown(wait=True, cancel_futures=True)
                        break

    # Trust nothing on disk that was not re-hashed in this run.
    verified = {d for d in wanted & set(found)
                if (img / f"{d}.jpg").exists() and _sha_file(img / f"{d}.jpg") == d}
    report = {"complete": wanted <= verified, "identities": str(args.ids), "source": str(args.hf_dir),
              "files_total": len(files), "files_scanned": len(progress["scanned"]),
              "rows_scanned": int(sum(progress["scanned"].values())), "splits": {}}
    for split, df in ids.items():
        hit = df["sha256"].isin(verified)
        entry = {"rows": int(len(df)), "found": int(hit.sum()), "missing": int((~hit).sum())}
        if "orig_path" in df:
            public = df["sha256"].map(found)
            both = hit & df["orig_path"].notna() & public.notna()
            entry["name_differs"] = int((public[both].map(lambda p: os.path.basename(str(p)))
                                         != df.loc[both, "orig_path"]).sum())
        report["splits"][split] = entry
        missing_file = out / f"missing_{split}.csv"
        if (~hit).any():
            df.loc[~hit].drop(columns=[c for c in ("path",) if c in df]).to_csv(missing_file, index=False)
        else:
            missing_file.unlink(missing_ok=True)
    _write_json(out / "coverage.json", report)

    summary = ", ".join(f"{s} {e['found']}/{e['rows']}" for s, e in report["splits"].items())
    if not report["complete"] and not args.allow_partial:
        for split in SPLITS:
            (man / f"split_{split}.parquet").unlink(missing_ok=True)
        print(f"incomplete: {summary}. Missing rows are in {out}/missing_*.csv; no manifests written "
              "(--allow-partial writes them anyway).", file=sys.stderr)
        return 2
    for split, df in ids.items():
        df = df[df["sha256"].isin(verified)].copy()
        df["path"] = [str((img / f"{d}.jpg").resolve()) for d in df["sha256"]]
        df["public_name"] = df["sha256"].map(found)
        df.to_parquet(man / f"split_{split}.parquet", index=False)
    print(f"{'complete' if report['complete'] else 'PARTIAL'}: {summary}; manifests in {man}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
