#!/usr/bin/env python3
"""Retrain the released detector (model/adapter + model/head.json) from its program on OpenFake-20K.

    export DINOV3_HUGE=/path/to/dinov3-vith16plus-pretrain-lvd1689m
    python method/scripts/fetch_openfake20k.py --hf-dir /data/openfake_hf --out /data/openfake20k
    python method/scripts/retrain_release.py --data /data/openfake20k --out runs/retrain --gpu 0

The program is programs/cand_i3035_s1_0.py, the detector the main search selected. Two stages:

  adapt    harness.t2.adapt_backbone with the program's lora_plan, train_image_op and adapt_loss:
           rank-8 LoRA on the attention of DINOv3-H+, 2 epochs over the 20,000 training rows,
           batch 32, AdamW 1e-4, seed 0 by default. Saved as a PEFT adapter in <out>/adapter;
           skipped when that directory already exists.
  readout  the adapter merged into the backbone; training rows re-extracted through the
           program's train_image_op, dev rows without; the program's own fit (logistic
           regression on the fused three-view feature); the threshold that maximises
           training-set balanced accuracy. This is the path that wrote model/head.json.

`--adapter model/adapter` skips training and refits the readout on the released adapter. That
run should reproduce model/head.json and the reference dev numbers (AUROC 0.9965, bACC 0.9701,
threshold -0.6158). It takes minutes, and it is the way to confirm that a rebuilt OpenFake-20K
matches ours before spending GPU time on adaptation.

<out>/report.json compares the result with the released files. Do not expect a retrained adapter
to be bit-identical to the released one on other hardware or library versions: adaptation runs
in bf16, and kernels differ between GPUs. The report therefore gives the adapter difference, the
agreement of dev scores with the released detector, and the dev metrics against the reference.
Benchmark numbers for a retrained detector come from eval/, as for the released one.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

METHOD = Path(__file__).resolve().parents[1]
REPO = METHOD.parent
PROGRAM = "cand_i3035_s1_0"
BACKBONE = "dinov3_h16"
ROWS = {"train": 20000, "dev": 4686}
# Printed by the run that wrote model/head.json, which refused to write unless it matched them.
REFERENCE = {"auroc": 0.9965, "bacc": 0.9701, "threshold": -0.6158207356929779}
TOLERANCE = {"auroc": 5e-4, "bacc": 5e-4, "threshold": 1e-3}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="output directory of fetch_openfake20k.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, help="use this PEFT adapter instead of training one (e.g. model/adapter)")
    ap.add_argument("--released", type=Path, default=REPO / "model", help="released model directory to compare with")
    ap.add_argument("--base", type=Path, help="DINOv3-ViT-H+/16 directory (default: $DINOV3_HUGE)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10, help="data-loader workers")
    ap.add_argument("--allow-partial", action="store_true",
                    help="train on an incomplete OpenFake-20K (the result is then not the released recipe)")
    return ap.parse_args(argv)


def configure(args) -> None:
    """Environment the harness reads at import time; must run before torch or harness is imported."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["TRAIN_GPUS"] = "0"  # the assigned card is index 0 inside this process
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["RSI_MANIFEST_DIR"] = str((args.data / "manifests").resolve())
    if args.allow_partial:
        os.environ.pop("RSI_STRICT_TRAIN_ROWS", None)
    else:
        os.environ["RSI_STRICT_TRAIN_ROWS"] = "1"  # as in the search: every frozen row is trained on
    if args.base:
        os.environ["DINOV3_HUGE"] = str(args.base.resolve())
    if not os.environ.get("DINOV3_HUGE"):
        raise SystemExit("set DINOV3_HUGE or pass --base")
    sys.path.insert(0, str(METHOD))


def check_data(args) -> dict:
    import pandas as pd
    cov_file = args.data / "coverage.json"
    coverage = json.loads(cov_file.read_text()) if cov_file.exists() else {}
    rows = {}
    for split in ROWS:
        path = args.data / "manifests" / f"split_{split}.parquet"
        if not path.exists():
            raise SystemExit(f"{path} not found; build it with method/scripts/fetch_openfake20k.py")
        df = pd.read_parquet(path)
        lacking = {"path", "leaf", "shard", "idx", "label", "generator"} - set(df.columns)
        if lacking:
            raise SystemExit(f"{path} lacks columns {sorted(lacking)}")
        rows[split] = int(len(df))
    complete = rows == ROWS and bool(coverage.get("complete"))
    if not complete and not args.allow_partial:
        raise SystemExit(f"OpenFake-20K is incomplete: {rows} rows, expected {ROWS} "
                         f"(coverage.json complete={coverage.get('complete')}). See missing_*.csv; "
                         "--allow-partial trains anyway, but the result is not the released recipe.")
    return {"rows": rows, "complete": complete}


def _release_memory() -> None:
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_program():
    import importlib
    return importlib.import_module(f"programs.{PROGRAM}").PROGRAM


def read_manifest(args, split: str):
    import pandas as pd
    df = pd.read_parquet(args.data / "manifests" / f"split_{split}.parquet")
    return df.sort_values(["leaf", "shard", "idx"]).reset_index(drop=True)


def _uncached(bb):
    """Disable the feature and pixel caches: they key on the base checkpoint, not on the merged adapter."""
    if getattr(bb, "cache_identity", None) is None:
        return bb
    try:
        bb.cache_identity = None
        return bb
    except Exception:
        import dataclasses
        return dataclasses.replace(bb, cache_identity=None)


def merged_backbone(adapter_dir: Path):
    """DINOv3-H+ with the adapter merged in, as model/inference.py and the release refit use it."""
    import torch
    from peft import PeftModel
    from harness.features import load_backbone
    from harness.t2 import _backbone_module
    bb = load_backbone(BACKBONE, device="cuda")
    merged = (PeftModel.from_pretrained(_backbone_module(bb), str(adapter_dir))
              .merge_and_unload().eval().requires_grad_(False))
    for cell in bb.forward.__closure__ or ():
        if isinstance(cell.cell_contents, torch.nn.Module):
            cell.cell_contents = merged
            break
    else:
        raise RuntimeError("could not find the backbone module in its forward closure")
    return _uncached(bb)


def adapt_stage(args, dest: Path) -> dict:
    import peft
    import torch
    import transformers
    from harness.budget import Budget
    from harness.t2 import adapt_backbone, normalise_plan
    from harness.torch_heads import pick_device
    from programs.detector_program import ProgramContext
    cls = load_program()
    plan = normalise_plan(getattr(cls, "lora_plan", None))
    ctx = ProgramContext(BACKBONE, 1280, args.seed)
    ctx.budget = Budget(tier="T2")
    program = cls(ctx)
    print(f"[adapt] {PROGRAM} seed={args.seed} plan={json.dumps(plan)}", flush=True)
    bb, peft_model, manifest, wall = adapt_backbone(program, plan, BACKBONE, args.seed, pick_device(),
                                                    workers=args.workers, budget=ctx.budget)
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    peft_model.save_pretrained(str(tmp))
    meta = {"program": PROGRAM, "seed": args.seed, "plan": plan, "train_rows": int(len(manifest)),
            "adapt_seconds": round(wall, 1), "gpu": torch.cuda.get_device_name(0),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__}}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, dest)
    del bb, peft_model
    _release_memory()
    print(f"[adapt] done in {wall / 60:.1f} min -> {dest}", flush=True)
    return meta


def extract_dev(args, adapter_dir: Path, views):
    from harness.t2 import extract_with
    bb = merged_backbone(adapter_dir)
    dev = extract_with(bb, read_manifest(args, "dev"), views, "cuda", seed=args.seed, workers=args.workers)
    del bb
    _release_memory()
    return dev


def readout_stage(args, adapter_dir: Path):
    import numpy as np
    from harness.evaluate import fit_threshold
    from harness.t2 import extract_with
    from programs.detector_program import ProgramContext
    cls = load_program()
    views = tuple(dict.fromkeys((*cls.views, "raw")))
    bb = merged_backbone(adapter_dir)
    op = cls(ProgramContext(BACKBONE, bb.dim, args.seed)).train_image_op
    t0 = time.time()
    train = extract_with(bb, read_manifest(args, "train"), views, "cuda", image_op=op,
                         seed=args.seed, workers=args.workers)
    dev = extract_with(bb, read_manifest(args, "dev"), views, "cuda", seed=args.seed, workers=args.workers)
    del bb
    _release_memory()
    print(f"[readout] train n={len(train)} dev n={len(dev)} extracted in {(time.time() - t0) / 60:.1f} min",
          flush=True)
    program = cls(ProgramContext(BACKBONE, train.dim, args.seed))
    program.fit(train)
    thr = fit_threshold(train.y, program.score(train))
    state = json.loads(program.get_state())
    head = {"w": np.ravel(state["w"]).astype(float).tolist(), "b": float(np.ravel(state["b"])[0]),
            "threshold": float(thr), "views": list(cls.views),
            "note": f"Readout retrained by method/scripts/retrain_release.py ({PROGRAM}, seed {args.seed})."}
    return head, program, dev, views


def dev_metrics(y, scores, threshold) -> dict:
    import numpy as np
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    s = np.asarray(scores, dtype=float)
    p = s >= threshold
    return {"n": int(len(y)), "auroc": float(roc_auc_score(y, s)),
            "bacc": float((p[y == 1].mean() + (~p[y == 0]).mean()) / 2)}


def score_with_head(head: dict, bundle, seed: int):
    from programs.detector_program import ProgramContext
    program = load_program()(ProgramContext(BACKBONE, bundle.dim, seed))
    program.set_state(json.dumps({"fitted": True, "w": head["w"], "b": head["b"]}))
    return program.score(bundle)


def _within(metrics: dict, keys) -> bool:
    return all(abs(metrics[k] - REFERENCE[k]) <= TOLERANCE[k] for k in keys)


def adapter_difference(a: Path, b: Path) -> dict:
    from safetensors.torch import load_file
    A = load_file(str(a / "adapter_model.safetensors"))
    B = load_file(str(b / "adapter_model.safetensors"))
    if set(A) != set(B):
        return {"same_keys": False, "only_ours": len(set(A) - set(B)), "only_released": len(set(B) - set(A))}
    diff = [(A[k].float() - B[k].float()) for k in sorted(A)]
    num = sum(float(d.pow(2).sum()) for d in diff) ** 0.5
    den = sum(float(B[k].float().pow(2).sum()) for k in sorted(A)) ** 0.5
    max_abs = max(float(d.abs().max()) for d in diff)
    return {"same_keys": True, "tensors": len(diff), "max_abs_diff": max_abs,
            "relative_l2_diff": num / den if den else None, "identical": max_abs == 0.0}


def compare(args, adapter: Path, head: dict, dev, ours, views) -> dict:
    import numpy as np
    released = args.released
    rel_head = json.loads((released / "head.json").read_text())
    same_adapter = _sha(adapter / "adapter_model.safetensors") == _sha(released / "adapter" / "adapter_model.safetensors")
    rel_dev = dev if same_adapter else extract_dev(args, released / "adapter", views)
    rel_scores = score_with_head(rel_head, rel_dev, args.seed)
    _, ia, ib = np.intersect1d(dev.row_ids, rel_dev.row_ids, return_indices=True)
    w, rw = np.asarray(head["w"]), np.asarray(rel_head["w"])
    out = {
        "released_dir": str(released),
        "same_adapter": same_adapter,
        "released_dev": {**dev_metrics(rel_dev.y, rel_scores, rel_head["threshold"]),
                         "threshold": rel_head["threshold"]},
        "head": {"w_cosine": float(w @ rw / (np.linalg.norm(w) * np.linalg.norm(rw))),
                 "b_diff": float(head["b"] - rel_head["b"]),
                 "threshold_diff": float(head["threshold"] - rel_head["threshold"])},
        "dev_rows_compared": int(len(ia)),
        "dev_score_correlation": float(np.corrcoef(ours[ia], rel_scores[ib])[0, 1]),
        "dev_decision_agreement": float(np.mean((ours[ia] >= head["threshold"])
                                                == (rel_scores[ib] >= rel_head["threshold"]))),
    }
    if not same_adapter:
        out["adapter"] = adapter_difference(adapter, released / "adapter")
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    configure(args)
    data = check_data(args)
    import numpy as np
    import torch
    torch.use_deterministic_algorithms(True)  # as in scripts/score_one.py
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"program": PROGRAM, "seed": args.seed, "data": data, "reference_dev": REFERENCE}

    if args.adapter:
        adapter = args.adapter.resolve()
        report["adapter"] = {"path": str(adapter), "trained_here": False}
    else:
        adapter = (args.out / "adapter").resolve()
        if adapter.exists():
            print(f"[adapt] reusing {adapter}", flush=True)
            meta = adapter / "meta.json"
            report["adapter"] = {"path": str(adapter), "trained_here": True,
                                 **(json.loads(meta.read_text()) if meta.exists() else {})}
        else:
            report["adapter"] = {"path": str(adapter), "trained_here": True, **adapt_stage(args, adapter)}

    head, program, dev, views = readout_stage(args, adapter)
    (args.out / "head.json").write_text(json.dumps(head) + "\n")
    ours = program.score(dev)
    np.savez(args.out / "dev_scores.npz", row_ids=dev.row_ids, y=dev.y, score=ours)
    report["dev"] = {**dev_metrics(dev.y, ours, head["threshold"]), "threshold": head["threshold"]}
    report["dev_matches_reference"] = _within({**report["dev"]}, ("auroc", "bacc", "threshold"))

    if (args.released / "head.json").exists() and (args.released / "adapter").exists():
        report["released"] = cmp = compare(args, adapter, head, dev, ours, views)
        # The released detector on your dev rows: tests the data and harness, independent of training.
        report["data_matches_ours"] = _within(cmp["released_dev"], ("auroc", "bacc"))
        if cmp["same_adapter"]:
            report["head_reproduced"] = (cmp["head"]["w_cosine"] > 0.9999
                                         and abs(cmp["head"]["threshold_diff"]) < TOLERANCE["threshold"])
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    r = report["dev"]
    print(f"\ndev (this run)      AUROC {r['auroc']:.4f}  bACC {r['bacc']:.4f}  threshold {r['threshold']:.4f}")
    print(f"dev (reference)     AUROC {REFERENCE['auroc']:.4f}  bACC {REFERENCE['bacc']:.4f}  "
          f"threshold {REFERENCE['threshold']:.4f}")
    if "released" in report:
        c = report["released"]
        print(f"dev (released)      AUROC {c['released_dev']['auroc']:.4f}  bACC {c['released_dev']['bacc']:.4f}"
              f"   -> data matches ours: {report['data_matches_ours']}")
        print(f"vs released: score corr {c['dev_score_correlation']:.6f}, decision agreement "
              f"{c['dev_decision_agreement']:.4f}, head cosine {c['head']['w_cosine']:.6f}")
        if "head_reproduced" in report:
            print(f"head.json reproduced on the released adapter: {report['head_reproduced']}")
        if "adapter" in c:
            print(f"adapter vs released: {json.dumps(c['adapter'])}")
    print(f"\nwrote {args.out}/adapter, head.json, report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
