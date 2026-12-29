"""fetch_openfake20k: content-addressed rebuild of OpenFake-20K from parquet files."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_openfake20k.py"


def _module():
    spec = importlib.util.spec_from_file_location("fetch_openfake20k", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jpeg(i: int) -> bytes:
    return b"\xff\xd8test-jpeg-%d\xff\xd9" % i


def _hf_file(directory: Path, name: str, items) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    images = pa.array([{"bytes": b, "path": n} for b, n in items],
                      type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
    path = directory / name
    pq.write_table(pa.table({"image": images, "label": pa.array(["x"] * len(items))}), path)
    return path


def _identities(directory: Path, train, dev) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for split, items in (("train", train), ("dev", dev)):
        rows = [dict(leaf="openfake/train_00000", shard=0, idx=k, label=k % 2, fmt="JPEG", width=512,
                     height=512, generator="g", sha256=hashlib.sha256(b).hexdigest(), orig_path=n)
                for k, (b, n) in enumerate(items)]
        pd.DataFrame(rows).to_parquet(directory / f"split_{split}.parquet", index=False)


def _run(mod, hf, ids, out, *extra):
    return mod.main(["--hf-dir", str(hf), "--ids", str(ids), "--out", str(out), "--workers", "1",
                     "--batch-rows", "2", *extra])


def test_rebuilds_both_splits_by_content(tmp_path):
    mod = _module()
    train = [(_jpeg(i), f"{i}.jpg") for i in range(3)]
    dev = [(_jpeg(10 + i), f"{10 + i}.jpg") for i in range(2)]
    noise = [(_jpeg(100 + i), f"{100 + i}.jpg") for i in range(4)]
    hf = tmp_path / "hf" / "data"
    _hf_file(hf, "train-00000-of-00002.parquet", [noise[0], dev[1], train[2], noise[1]])
    _hf_file(hf, "train-00001-of-00002.parquet", [train[0], noise[2], dev[0], train[1], noise[3]])
    _identities(tmp_path / "ids", train, dev)

    assert _run(mod, tmp_path / "hf", tmp_path / "ids", tmp_path / "out") == 0
    coverage = json.loads((tmp_path / "out" / "coverage.json").read_text())
    assert coverage["complete"] and coverage["splits"]["train"] == {"rows": 3, "found": 3, "missing": 0,
                                                                   "name_differs": 0}
    for split, items in (("train", train), ("dev", dev)):
        df = pd.read_parquet(tmp_path / "out" / "manifests" / f"split_{split}.parquet")
        assert list(df["idx"]) == list(range(len(items)))  # identity order is kept
        for row, (raw, _) in zip(df.itertuples(), items):
            assert Path(row.path).read_bytes() == raw
            assert hashlib.sha256(Path(row.path).read_bytes()).hexdigest() == row.sha256


def test_missing_identity_writes_no_manifest_unless_allowed(tmp_path):
    mod = _module()
    train = [(_jpeg(i), f"{i}.jpg") for i in range(3)]
    dev = [(_jpeg(10), "10.jpg")]
    _hf_file(tmp_path / "hf", "train-0.parquet", [train[0], train[1], dev[0]])  # train[2] absent
    _identities(tmp_path / "ids", train, dev)

    assert _run(mod, tmp_path / "hf", tmp_path / "ids", tmp_path / "out") == 2
    assert not (tmp_path / "out" / "manifests" / "split_train.parquet").exists()
    missing = pd.read_csv(tmp_path / "out" / "missing_train.csv")
    assert list(missing["sha256"]) == [hashlib.sha256(train[2][0]).hexdigest()]
    assert not (tmp_path / "out" / "missing_dev.csv").exists()

    assert _run(mod, tmp_path / "hf", tmp_path / "ids", tmp_path / "out", "--allow-partial") == 0
    assert len(pd.read_parquet(tmp_path / "out" / "manifests" / "split_train.parquet")) == 2
    assert not json.loads((tmp_path / "out" / "coverage.json").read_text())["complete"]


def test_resume_skips_scanned_files(tmp_path):
    mod = _module()
    train = [(_jpeg(i), f"{i}.jpg") for i in range(2)]
    dev = [(_jpeg(10), "10.jpg")]
    _identities(tmp_path / "ids", train, dev)
    first = _hf_file(tmp_path / "hf", "train-0.parquet", [train[0], dev[0]])
    assert _run(mod, tmp_path / "hf", tmp_path / "ids", tmp_path / "out") == 2

    first.write_bytes(b"not a parquet file")  # rescanning it would raise
    _hf_file(tmp_path / "hf", "train-1.parquet", [train[1]])
    assert _run(mod, tmp_path / "hf", tmp_path / "ids", tmp_path / "out") == 0
    progress = json.loads((tmp_path / "out" / "progress.json").read_text())
    assert sorted(progress["scanned"]) == ["train-0.parquet", "train-1.parquet"]


def test_tampered_image_is_not_trusted(tmp_path):
    mod = _module()
    train = [(_jpeg(i), f"{i}.jpg") for i in range(2)]
    dev = [(_jpeg(10), "10.jpg")]
    _identities(tmp_path / "ids", train, dev)
    _hf_file(tmp_path / "hf", "train-0.parquet", [*train, *dev])
    assert _run(mod, tmp_path / "hf", tmp_path / "ids", tmp_path / "out") == 0

    digest = hashlib.sha256(train[0][0]).hexdigest()
    (tmp_path / "out" / "images" / f"{digest}.jpg").write_bytes(b"corrupted")
    assert _run(mod, tmp_path / "hf", tmp_path / "ids", tmp_path / "out") == 2
    assert not (tmp_path / "out" / "manifests" / "split_train.parquet").exists()
