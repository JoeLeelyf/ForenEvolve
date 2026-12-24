"""Single-flight reuse for the strictly default BCE adaptation path only."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from programs.detector_program import DetectorProgram

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".scratch" / "t2-adapter-cache"


def adapt(program, plan, backbone, seed, device, budget):
    from harness.t2 import adapt_backbone, _train_manifest, _backbone_module
    import torch
    default = (getattr(program.adapt_loss, "__func__", None) is DetectorProgram.adapt_loss
               and getattr(program.train_image_op, "__func__", None) is DetectorProgram.train_image_op
               and not program.synth_plan and not program.adapt_needs_patch
               and backbone == "dinov3_h16")
    if not default:
        return adapt_backbone(program, plan, backbone, seed, device, budget=budget)
    from harness.feature_cache import checkpoint_revision, manifest_key
    manifest = _train_manifest(int(plan["rows"]), seed)
    identity = {"plan": plan, "seed": seed, "view": program.views[0],
                "backbone": backbone, "manifest": manifest_key(manifest),
                "torch": torch.__version__, "cuda": torch.version.cuda}
    frozen = ROOT / ".runtime/experiment.json"
    if frozen.exists():
        experiment = json.loads(frozen.read_text())
        identity.update(weights=experiment["weights"]["digest"], release=experiment["release"]["digest"],
                        experiment_id=experiment["experiment_id"])
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for name in ("t2.py", "t1.py", "features.py", "mds.py", "adapter_cache.py"):
        digest.update((ROOT / "harness" / name).read_bytes())
    # Reachable only for dinov3_h16 -- the guard above returns for every other
    # backbone -- but resolved by name anyway, so widening that guard does not
    # quietly start hashing a checkpoint this run never loads.
    checkpoint_revision(backbone, digest)
    key = digest.hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / key
    with (CACHE / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        budget.check_wall()
        if (dest / "complete.json").exists():
            import time
            from peft import PeftModel
            from harness.features import load_backbone
            started = time.monotonic()
            bb = load_backbone(backbone, device=device)
            wrapper = PeftModel.from_pretrained(_backbone_module(bb), str(dest))
            wrapper.eval().requires_grad_(False)
            manifest = manifest.assign(_pair_id=-1, _synth=None)
            print(f"  [t2] adapter cache hit {key[:12]}", flush=True)
            return bb, wrapper, manifest, time.monotonic() - started
        result = adapt_backbone(program, plan, backbone, seed, device, budget=budget)
        # Shared publication lock also bounds total persistent adapter storage.
        with (CACHE / ".publish.lock").open("a") as publish:
            fcntl.flock(publish, fcntl.LOCK_EX)
            used = sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file())
            if used < 1024**3:
                with tempfile.TemporaryDirectory(dir=CACHE, prefix="pending-") as td:
                    result[1].save_pretrained(td)
                    Path(td, "complete.json").write_text(json.dumps(identity, sort_keys=True))
                    os.rename(td, dest)
        return result
