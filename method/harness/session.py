"""Per-session read capabilities for prepared experiments."""
from contextvars import ContextVar
from functools import lru_cache
import json
from pathlib import Path

CURRENT = ContextVar("research_candidate", default="")
ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def experiment():
    p = ROOT / ".runtime/experiment.json"
    return json.loads(p.read_text()) if p.exists() else None


def program_names():
    from harness.experiment import PUBLIC_PROGRAMS
    names = {Path(p).stem for p in PUBLIC_PROGRAMS} | {CURRENT.get()}
    exp = experiment()
    if exp and exp["spec"]["policy"]["history"]:
        from harness.research import ResearchStore
        names.update(ResearchStore(ROOT).all("results"))
    return names - {""}


def permits_tool(name):
    exp = experiment()
    if not exp:
        return True
    policy = exp["spec"]["policy"]
    if name in {"list_source_repos", "list_source_files", "read_source"}:
        return policy["sources"]
    if name in {"open_family", "search_knowledge", "read_knowledge"}:
        return policy["literature"]
    return True


def resolve_public(relative):
    """Return physical public file path, or refuse before any filesystem read."""
    exp = experiment()
    if not exp:
        return ROOT / relative
    p = Path(relative)
    parts = p.parts
    if not parts:
        return ROOT
    if parts[0] == "programs":
        if len(parts) == 1:
            return ROOT / p
        if len(parts) == 2 and (p.name == "__init__.py" or p.suffix == ".py" and p.stem in program_names()):
            return ROOT / p
    if parts[0] == "harness":
        allowed = {"__init__.py", "torch_heads.py", "t2.py"}
        if len(parts) == 1 or len(parts) == 2 and p.name in allowed:
            return ROOT / ".public" / p
    if parts[0] == "knowledge" and exp["spec"]["policy"]["literature"]:
        if len(parts) == 1 or (len(parts) >= 2 and parts[1] == "literature"):
            return ROOT / p
    if parts[:2] == ("data", "feats"):
        if len(parts) == 2:
            return ROOT / p
        if len(parts) == 3 and p.name.startswith("split_train__"):
            return ROOT / p
        if len(parts) == 3 and p.name.startswith("split_dev__") and exp["spec"]["policy"]["visible_dev"]:
            return ROOT / p
    raise ValueError("this file is outside the current experiment's public projection")
