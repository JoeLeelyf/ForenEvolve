"""Exercise generated interfaces before any expensive pixel adaptation."""
import random
import ast
import inspect
import textwrap

import numpy as np
import torch

from harness.inner_loop import BATCH_SHIFT_LIMIT, check_refit, label_leak_shift, batch_invariance_shift
from harness.t2 import AdaptBatch, normalise_plan
from harness.torch_heads import pick_device
from programs.detector_program import DetectorProgram, ProgramContext


def candidate_preflight(cls, workspace, spec):
    tier = getattr(cls, "tier", "T0")
    if tier not in spec["slots"]:
        raise ValueError("candidate tier is outside the workspace capabilities")
    views = tuple(getattr(cls, "views", ("raw",)))
    if not set(views).issubset(spec["dataset"]["views"]):
        raise ValueError("undeclared experiment view")
    caps = spec["capabilities"]
    if (tier == "T0" or not caps["image_op"]) and cls.train_image_op is not DetectorProgram.train_image_op:
        raise ValueError("image operations are not allowed in this arm/tier")
    if (tier == "T0" or not caps["synth"]) and getattr(cls, "synth_plan", None):
        raise ValueError("synthesis is not allowed in this arm/tier")
    if not caps["head"]:
        from programs.baseline_linear_probe import LinearProbe
        if (cls.fit is not LinearProbe.fit or cls.score is not LinearProbe.score
                or cls.__init__ is not LinearProbe.__init__ or views != ("raw",)):
            raise ValueError("adapter-only requires the fixed LinearProbe initialization, fit, score and raw view")
    if tier == "T2":
        plan = normalise_plan(cls.lora_plan)
        if int(plan["rows"]) != spec["dataset"]["train_rows"]:
            raise ValueError("adapter must use the same fixed training rows as all tiers")
    train, _ = workspace.bundles_for(views)
    ctx = ProgramContext(workspace.backbone, train.dim, spec["seed"])
    p, q = cls(ctx), cls(ctx)
    image_checked = False
    if cls.train_image_op is not DetectorProgram.train_image_op:
        from PIL import Image
        for width, height, row in ((512, 640, 0), (640, 512, 1), (512, 640, 2), (640, 512, 3)):
            pixels = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
            image = Image.fromarray(pixels)
            try:
                a = p.train_image_op(image.copy(), np.random.default_rng((spec["seed"], row)))
                b = q.train_image_op(image.copy(), np.random.default_rng((spec["seed"], row)))
            except Exception as exc:
                raise ValueError("train_image_op receives a PIL.Image RGB and numpy Generator, "
                                 "not a feature vector or numpy image array: " + str(exc)) from exc
            if not isinstance(a, Image.Image) or not isinstance(b, Image.Image):
                raise ValueError("train_image_op must return PIL.Image; convert any numpy result with Image.fromarray")
            if a.size != b.size or a.mode != b.mode or a.tobytes() != b.tobytes():
                raise ValueError("train_image_op must be deterministic for the supplied per-row RNG")
        image_checked = True
    # Full cached training support avoids rejecting otherwise valid algorithms
    # merely because an artificial tiny fit had too few rows/components.
    p.fit(train)
    q.fit(train)
    probe = train.subset(np.arange(min(len(train), 64)))
    check_refit(p, q, [probe])
    if label_leak_shift(p, probe, spec["seed"]) > 1e-9:
        raise ValueError("LABEL LEAK in preflight")
    if batch_invariance_shift(p, probe, spec["seed"]) > BATCH_SHIFT_LIMIT:
        raise ValueError("BATCH DEPENDENCE in preflight")
    from harness.evaluate import fit_threshold
    threshold = fit_threshold(train.y, p.score(train))
    diagnostics = {"fit_score": "passed", "feature_dimension": train.dim, "train_rows": len(train),
                   "train_threshold": threshold}
    if image_checked:
        diagnostics["image_op"] = "PIL input/output and deterministic non-square images passed"
    if tier == "T2":
        device = pick_device()
        gradients = []
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
          with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            torch.manual_seed(spec["seed"])
            trial = cls(ctx)
            # A fit-only cache cannot initialize an earlier LoRA objective.
            try:
                tree = ast.parse(textwrap.dedent(inspect.getsource(cls.adapt_loss)))
                reads = {v.attr for v in ast.walk(tree) if isinstance(v, ast.Attribute)
                         and isinstance(v.value, ast.Name) and v.value.id == 'self'
                         and isinstance(v.ctx, ast.Load)}
                unavailable = sorted(k for k in reads if k in vars(trial) and k in vars(p)
                                     and (vars(trial)[k] is None or isinstance(vars(trial)[k], dict) and not vars(trial)[k])
                                     and vars(p)[k] is not None
                                     and not (isinstance(vars(p)[k], dict) and not vars(p)[k]))
                if unavailable:
                    diagnostics['mechanism_warnings'] = [
                        'adapt_loss reads state initialized only by later fit: ' + ', '.join(unavailable) +
                        '. This is not evidence that those mechanism terms operated during adaptation.']
            except (OSError, TypeError, SyntaxError):
                pass
            for n, single_class, paired in ((1, True, False), (21, False, False), (32, True, False), (32, False, True)):
                pooled = torch.randn(n, train.dim, device=device, requires_grad=True)
                patch = torch.randn(n, 16, train.dim, device=device, requires_grad=True) if getattr(cls, "adapt_needs_patch", False) else None
                head = torch.nn.Linear(train.dim, 1, device=device)
                batch = AdaptBatch(pooled, patch, torch.rand(n, 3, 224, 224, device=device),
                                   torch.zeros(n, device=device) if single_class else (torch.arange(n, device=device) % 2).float(),
                                   np.array([str(i % 4) for i in range(n)]), np.arange(n)//2 if paired else np.full(n, -1))
                loss = cls(ctx).adapt_loss(batch, head)
                if loss.ndim or not torch.isfinite(loss) or not loss.requires_grad:
                    raise ValueError("adapt_loss is not a finite differentiable scalar")
                loss.backward()
                grad = sum(float(x.grad.detach().norm()) for x in (pooled, patch) if x is not None and x.grad is not None)
                if not np.isfinite(grad):
                    raise ValueError("nonfinite adapter-feature gradient")
                gradients.append(grad)
            # Retain one instance over multiple backwards to exercise EMA/state.
            head = torch.nn.Linear(train.dim, 1, device=device)
            for step in range(3):
                pooled = torch.randn(8, train.dim, device=device, requires_grad=True)
                patch = torch.randn(8, 16, train.dim, device=device, requires_grad=True) if getattr(cls, 'adapt_needs_patch', False) else None
                batch = AdaptBatch(pooled, patch, torch.zeros(8, 3, 224, 224, device=device),
                                   (torch.arange(8, device=device) % 2).float(), np.full(8, 'probe'), np.full(8, -1))
                head.zero_grad(set_to_none=True)
                loss = trial.adapt_loss(batch, head)
                if loss.ndim or not torch.isfinite(loss) or not loss.requires_grad:
                    raise ValueError('sequential adapt_loss is not a finite differentiable scalar')
                try:
                    loss.backward()
                except RuntimeError as exc:
                    raise ValueError(f'sequential adapt_loss backward failed at step {step}: {exc}') from exc
                if any(x.grad is not None and not torch.isfinite(x.grad).all() for x in (pooled, patch) if x is not None):
                    raise ValueError('nonfinite sequential adapter-feature gradient')
            diagnostics['sequential_backward_steps'] = 3
            if not any(g > 0 for g in gradients):
                raise ValueError("adapt_loss has no gradient to adapted features")
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        diagnostics["feature_gradient_norms"] = gradients
    return diagnostics
