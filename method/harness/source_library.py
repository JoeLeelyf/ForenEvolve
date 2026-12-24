"""Read-only text access to explicitly approved paper implementations."""
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "knowledge/source_registry.json"
CHECKOUTS = ROOT / ".scratch/paper_sources"
DEFAULT_BASE = Path(os.environ.get("RSI_SOURCE_BASE", "data/source_repositories"))
NAMES = ("AIDE-main", "AlignedForensics-master", "DRCT-main",
         "Dual-Data-Alignment-main", "Effort-AIGI-Detection-main",
         "FatFormer-main", "MIRROR-main", "SAFE-main")
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".toml", ".cfg"}


def registry():
    if not REGISTRY.exists():
        return {"repositories": []}
    return json.loads(REGISTRY.read_text())


def registry_digest():
    return hashlib.sha256(REGISTRY.read_bytes()).hexdigest() if REGISTRY.exists() else None


def registered_repositories():
    out = {}
    for row in registry()["repositories"]:
        name = row["name"]
        if row.get("status") != "verified" or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            continue
        root = CHECKOUTS / name
        head = root / ".git/HEAD"
        try:
            if root.resolve() != root or head.resolve() != head:
                continue
            if head.read_text().strip() != row["commit"]:
                continue
        except OSError:
            continue
        out[name] = row
    return out


def repositories():
    from harness.session import experiment
    base = Path(os.environ.get("UFBENCH_ROOT", str(DEFAULT_BASE))) / "_src" / "AIGI"
    roots = {name: base / name for name in NAMES
             if not experiment() and (base / name).is_dir() and not (base / name).is_symlink()}
    roots.update({name: CHECKOUTS / name for name in registered_repositories()})
    return roots


def resolve(repo, path):
    roots = repositories()
    if repo not in roots:
        raise ValueError("unknown source repository")
    root = roots[repo].resolve()
    rel = Path(path)
    if rel.is_absolute() or any(p.startswith(".") for p in rel.parts):
        raise ValueError("source path must be relative and public")
    target = root / rel
    if target.resolve() != target or not target.is_relative_to(root):
        raise ValueError("source symlinks and path escapes are forbidden")
    if target.suffix.lower() not in TEXT_SUFFIXES or not target.is_file():
        raise ValueError("only source text files are available")
    if target.stat().st_size > 2_000_000:
        raise ValueError("source file exceeds text size limit")
    row = registered_repositories().get(repo)
    if row is not None:
        expected = row.get("file_sha256", {}).get(rel.as_posix())
        if not expected or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError("source file does not match the pinned registry")
    return target


def files(repo):
    roots = repositories()
    if repo not in roots:
        raise ValueError("unknown source repository")
    root = roots[repo]
    found = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (Path(directory) / d).is_symlink())
        for name in sorted(names):
            rel = str((Path(directory) / name).relative_to(root))
            try:
                resolve(repo, rel)
            except ValueError:
                continue
            found.append(rel)
    return sorted(found)


def read(repo, path, start=1, limit=80):
    target = resolve(repo, path)
    start, limit = max(1, int(start)), min(80, max(1, int(limit)))
    lines = target.read_text(errors="replace").splitlines()
    if start > len(lines):
        raise ValueError("source range is empty; no read evidence was recorded")
    body = "\n".join(f"{i + start}: {line}" for i, line in enumerate(lines[start-1:start-1+limit]))
    row = registered_repositories().get(repo)
    identity = f"\n[commit={row['commit']}; registry_sha256={registry_digest()}]" if row else "\n[legacy source; version not pinned in expansion registry]"
    return body[:7000] + f"\n[lines {start}-{min(start+limit-1, len(lines))} of {len(lines)}; paginate with start]" + identity


def entry_sources(entry):
    """Mechanism-specific pinned entry points; never infer compatibility from a title."""
    return [dict(repo=r['name'], commit=r['commit'], compatibility=r.get('compatibility', ''),
                 limitations=r.get('limitations', ''), anchors=r.get('anchors', []))
            for r in registered_repositories().values()
            if entry.id == r.get('source_entry') or entry.id in r.get('existing_entry_ids', [])]


def coverage():
    rows = registry()["repositories"]
    active = registered_repositories()
    roots = repositories()
    return {"registry_sha256": registry_digest(),
            "requested": len(rows),
            "fetched": sum(bool(r.get("commit")) for r in rows),
            "with_python": sum(r.get("python_files", 0) > 0 for r in rows),
            "identity_verified_with_code": sum(r.get("status") == "verified" for r in rows),
            "connected_pinned": len(active),
            "connected_legacy": sum(n in roots for n in NAMES),
            "connected_total": len(roots),
            "excluded": {r["name"]: r.get("exclusion_reason", r["status"]) for r in rows if r["name"] not in active},
            "paper_ids_mapped": sorted({r["paper_id"] for r in active.values()}),
            "previous_entry_ids_linked": sorted({i for r in active.values() for i in r.get("existing_entry_ids", [])})}
