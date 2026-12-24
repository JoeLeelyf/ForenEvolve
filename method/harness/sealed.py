"""The sealed test set: outside the workspace, budgeted, and logged.

Meta-Harness keeps its test set in a directory "never exposed during evolution"
and permanently bans further evolution once ``--test`` has run. Both properties
are kept here, with one honest difference stated up front.

**This is procedural isolation, not enforced isolation.** The proposer's
``run_python`` executes arbitrary Python as the same user that owns the sealed
directory, so a program that wanted to read it could. Making that impossible
would mean running agent subprocesses under a separate uid, which on this
machine would require loosening permissions on a shared environment tree — a
worse trade than the protection is worth. What exists instead:

  * the data lives outside the project root, so nothing in the workspace
    references it and no tool path resolves to it;
  * ``proposer.tools`` refuses any source that mentions the sealed path;
  * every evaluation is appended to a ledger with a timestamp, the program, and
    the scores, so an unplanned read is visible afterwards even though it is not
    prevented;
  * a query budget caps how many times the set can be scored at all.

The budget is the part that matters most. A held-out set consulted often enough
stops being held out — it becomes a validation set with extra steps, and the
gap between dev and test stops meaning anything. Spending it is meant to hurt.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np

# Deliberately outside the project root, and not derived from __file__, so that
# nothing inside the workspace can reach it by relative path.
SEALED_ROOT = os.environ.get("RSI_SEALED_ROOT", "data/sealed")
LEDGER = os.path.join(SEALED_ROOT, "access_ledger.jsonl")
STATE = os.path.join(SEALED_ROOT, "state.json")

# How many times the sealed set may be scored, ever, for one project.
# Chosen small on purpose: the intended pattern is one final evaluation of the
# programs that survived on dev, not a second search loop.
DEFAULT_BUDGET = 12


@dataclass
class SealedSet:
    """One sealed evaluation set, loaded only inside this module."""

    name: str
    views: dict
    y: np.ndarray
    generator: np.ndarray
    fmt: np.ndarray
    width: np.ndarray
    height: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


def _state() -> dict:
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {"budget": DEFAULT_BUDGET, "spent": 0, "finalized": False}


def _save_state(s: dict) -> None:
    os.makedirs(SEALED_ROOT, exist_ok=True)
    with open(STATE, "w") as f:
        json.dump(s, f, indent=2)


def remaining_budget() -> int:
    s = _state()
    return max(0, s["budget"] - s["spent"])


def _log(payload: dict) -> None:
    os.makedirs(SEALED_ROOT, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"t": time.time(), **payload}) + "\n")


def available_sets() -> list[str]:
    """Names of sealed sets on disk. Safe to call — returns names, not data."""
    d = os.path.join(SEALED_ROOT, "feats")
    if not os.path.isdir(d):
        return []
    names = set()
    for f in os.listdir(d):
        if f.endswith(".npz"):
            names.add(f.split("__")[0])
    return sorted(names)


def load_set(name: str, backbone: str, views: tuple[str, ...]) -> SealedSet:
    """Load one sealed set. Intended for use only by ``evaluate_sealed``."""
    d = os.path.join(SEALED_ROOT, "feats")
    loaded = {}
    for v in views:
        suffix = "" if v == "raw" else f"__{v}"
        path = os.path.join(d, f"{name}__{backbone}{suffix}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"sealed set {name} lacks view {v} ({path})")
        loaded[v] = np.load(path, allow_pickle=True)

    ok = np.ones(len(loaded["raw"]["y"]), dtype=bool)
    for z in loaded.values():
        ok &= z["ok"].astype(bool)
    base = loaded["raw"]
    return SealedSet(
        name=name,
        views={k: z["F"][ok] for k, z in loaded.items()},
        y=base["y"][ok],
        generator=base["generator"][ok],
        fmt=base["fmt"][ok],
        width=base["width"][ok],
        height=base["height"][ok],
    )


def evaluate_sealed(
    program,
    program_name: str,
    backbone: str,
    set_names: list[str] | None = None,
    note: str = "",
) -> dict:
    """Score a fitted program against the sealed sets. Spends one budget unit.

    Raises once the budget is exhausted rather than degrading quietly, because a
    silent fallback is exactly how a sealed set turns into a dev set.
    """
    from programs.detector_program import FeatureBundle
    from sklearn.metrics import roc_auc_score

    s = _state()
    if s["spent"] >= s["budget"]:
        raise PermissionError(
            f"sealed budget exhausted ({s['spent']}/{s['budget']}). "
            "Further evaluations would make this a validation set."
        )

    views = tuple(getattr(type(program), "views", ("raw",)))
    names = set_names or available_sets()
    out: dict = {"program": program_name, "backbone": backbone,
                 "views": list(views), "note": note, "sets": {}}

    for name in names:
        try:
            ss = load_set(name, backbone, views)
        except FileNotFoundError as exc:
            out["sets"][name] = {"error": str(exc)}
            continue
        bundle = FeatureBundle(
            F=ss.views["raw"], y=ss.y, groups=ss.generator, generator=ss.generator,
            fmt=ss.fmt, width=ss.width, height=ss.height,
            backbone=backbone, views=dict(ss.views),
        )
        scores = program.score(bundle)
        rec = {"n": int(len(ss))}
        if len(np.unique(ss.y)) > 1:
            rec["auc"] = round(float(roc_auc_score(ss.y, scores)), 4)
            per = {}
            real = ss.y == 0
            for g in sorted(set(ss.generator[ss.y == 1])):
                m = (ss.generator == g) | real
                if int((ss.generator == g).sum()) >= 20 and len(np.unique(ss.y[m])) > 1:
                    per[str(g)] = round(float(roc_auc_score(ss.y[m], scores[m])), 4)
            rec["per_generator"] = per
        out["sets"][name] = rec

    s["spent"] += 1
    _save_state(s)
    out["budget_spent"] = s["spent"]
    out["budget_remaining"] = s["budget"] - s["spent"]
    _log(out)
    return out


def finalize() -> None:
    """Mark the project finalised. No further sealed evaluation is permitted."""
    s = _state()
    s["finalized"] = True
    s["budget"] = s["spent"]
    _save_state(s)
    _log({"event": "finalized", "spent": s["spent"]})
