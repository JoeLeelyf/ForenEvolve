"""Tools the proposer can call, and the boundary it cannot cross.

Meta-Harness enforces its scope rules through the proposer's prompt ("Never
mention dataset names", "do not edit config.yaml"). Prompt-level rules are worth
having, but they are requests, not boundaries. Here the boundary is code:

  * writes land under ``programs/`` and nowhere else;
  * ``..`` and absolute escapes are rejected before any path is opened;
  * public source, knowledge and cached features are readable;
  * prototypes/imports run in read-only, networkless namespaces without private
    evaluator data, host credentials or GPU devices.

Reading the evaluator is deliberate. A proposer that cannot see the objective
optimises a guess at it.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import hashlib
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
WRITABLE_SUBDIR = "programs"
# 60k was the original allowance and it is far too much: a program in this
# archive is 18-20k characters, so three reads fill a third of the context
# window. One session died at 114,689 input tokens against a 131,072 limit.
MAX_READ_CHARS = 16_000
MAX_OUTPUT_CHARS = 8_000

# Subprocesses must run the same interpreter the harness runs on. Plain "python"
# resolves against PATH, which here is a bare interpreter without numpy or
# sklearn — a prototype would fail on import and the model would waste its turn
# debugging our environment instead of its mechanism.
PYTHON = os.environ.get("PY") or sys.executable


def _subprocess_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": ROOT + ":" + os.environ.get("PYTHONPATH", "")}


class ToolError(Exception):
    """Raised for a refused call. The message goes back to the model verbatim."""


def _resolve(path: str, *, for_write: bool = False) -> str:
    """Map a caller-supplied path into the workspace, or refuse."""
    if os.path.isabs(path):
        full = os.path.abspath(path)
    else:
        full = os.path.abspath(os.path.join(ROOT, path))

    full = os.path.realpath(full)
    if os.path.commonpath([full, ROOT]) != ROOT:
        raise ToolError(f"path escapes the workspace: {path}")

    rel = os.path.relpath(full, ROOT)
    parts = rel.split(os.sep)
    if (any(p.startswith(".") and p != "." for p in parts)
            or any(p in {"private", "jobs", "states"} for p in parts)):
        raise ToolError("private runtime files are not available to the proposer")
    allowed = {"programs", "harness", "knowledge", "proposer", "data", "logs", "_docs"}
    if rel != "." and parts[0] not in allowed:
        raise ToolError("read source, knowledge, public caches or the run archive")
    if parts[0] == "data" and len(parts) > 1 and parts[1] != "feats":
        raise ToolError("only public training/dev feature caches are available")

    if for_write:
        rel = os.path.relpath(full, ROOT)
        if not rel.startswith(WRITABLE_SUBDIR + os.sep):
            raise ToolError(
                f"writes are only allowed under {WRITABLE_SUBDIR}/; got {rel}. "
                "The evaluator, splits and gates are read-only by design."
            )
    if not for_write:
        from harness.session import experiment, resolve_public
        if experiment():
            try:
                full = str(resolve_public(rel))
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
    return full


def read_file(path: str, start: int = 1, limit: int = 250) -> str:
    """Read a slice of a text file, numbered so the model can refer to lines."""
    full = _resolve(path)
    if not os.path.isfile(full):
        raise ToolError(f"not a file: {path}")
    with open(full, errors="replace") as f:
        lines = f.readlines()
    chunk = lines[max(0, start - 1) : max(0, start - 1) + limit]
    body = "".join(f"{i + start:5d}| {ln}" for i, ln in enumerate(chunk))
    if len(body) > MAX_READ_CHARS:
        body = body[:MAX_READ_CHARS] + "\n... [truncated]"
    return body or "(empty range)"


def list_dir(path: str = ".") -> str:
    full = _resolve(path)
    if not os.path.isdir(full):
        raise ToolError(f"not a directory: {path}")
    entries = []
    for name in sorted(os.listdir(full)):
        p = os.path.join(full, name)
        try:
            _resolve(os.path.join(path, name))
        except ToolError:
            continue
        entries.append(f"{name}/" if os.path.isdir(p) else f"{name}  ({os.path.getsize(p)}B)")
    return "\n".join(entries) or "(empty)"


def grep(pattern: str, path: str = ".", max_hits: int = 60) -> str:
    """Literal-ish search via ripgrep if present, else Python fallback."""
    full = _resolve(path)
    try:
        if os.path.isdir(full):
            raise FileNotFoundError
        out = subprocess.run(
            ["rg", "-n", "--no-heading", "-m", str(max_hits), pattern, full],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode in (0, 1):
            return (out.stdout or "(no matches)")[:MAX_OUTPUT_CHARS]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    hits: list[str] = []
    walk = [full] if os.path.isfile(full) else []
    if os.path.isdir(full):
        for directory, dirs, files in os.walk(full):
            logical_dir = os.path.join(path, os.path.relpath(directory, full))
            kept = []
            for child in dirs:
                try:
                    _resolve(os.path.join(logical_dir, child))
                    kept.append(child)
                except ToolError:
                    pass
            dirs[:] = kept
            walk.extend(os.path.join(directory, f) for f in files
                        if f.endswith((".py", ".md", ".json", ".yaml", ".txt")))
    for fp in walk:
        try:
            logical = os.path.join(path, os.path.relpath(fp, full)) if os.path.isdir(full) else path
            checked = _resolve(logical)
            if os.path.realpath(checked) != os.path.realpath(fp):
                continue
            with open(fp, errors="replace") as fh:
                for i, ln in enumerate(fh, 1):
                    if pattern in ln:
                        hits.append(f"{logical}:{i}:{ln.rstrip()}")
                        if len(hits) >= max_hits:
                            return "\n".join(hits)
        except (OSError, ToolError):
            continue
    return "\n".join(hits) or "(no matches)"


def write_program(name: str, content: str) -> str:
    """Write a candidate to programs/<name>.py and import-check it.

    The import check runs here rather than in the outer loop so the model gets
    the traceback while it still has the context to fix it.
    """
    if not name.isidentifier():
        raise ToolError(f"program name must be a valid identifier, got {name!r}")
    tag = _CURRENT_CANDIDATE_TAG.get()
    if tag != "unattributed" and name != tag:
        raise ToolError(f"this session may only write {tag}")
    rel = f"{WRITABLE_SUBDIR}/{name}.py"
    full = _resolve(rel, for_write=True)
    with open(full, "w") as f:
        f.write(content)

    from proposer.sandbox import run_python as sandbox_python
    check = sandbox_python(f"import programs.{name} as m; print(getattr(m,'PROGRAM',None))")
    if check.returncode != 0:
        return (
            f"ERROR: saved {rel} but it does not import:\n"
            f"{check.stderr[-2000:]}\n"
            "Fix it and write again."
        )
    if "None" in check.stdout:
        return (
            f"ERROR: saved {rel} but module-level PROGRAM is not set. "
            "Add `PROGRAM = <YourClass>` at the end of the file."
        )
    return f"WROTE {rel}; imports cleanly, PROGRAM = {check.stdout.strip()}"


def run_python(code: str, timeout: int = 300) -> str:
    """Execute a prototype snippet in a scratch dir with the workspace importable.

    Meta-Harness makes prototyping mandatory for its proposer because candidates
    that skip it "tend to have bugs or produce no improvement". This is the tool
    that makes that step possible.

    The textual check provides immediate feedback; the filesystem and network
    boundary is enforced by bubblewrap, with a fail-closed missing-tool path.
    """
    from harness.sealed import SEALED_ROOT

    if SEALED_ROOT in code or "rsi-sealed" in code or "sealed" in code.lower():
        return (
            "REFUSED: this snippet references the sealed test set. That data is "
            "held out and scoring against it is not part of your job — it would "
            "turn the test set into a second dev set. Work from the dev splits."
        )

    from proposer.sandbox import run_python as sandbox_python
    out = sandbox_python(textwrap.dedent(code), timeout)
    from harness.session import experiment
    if experiment():
        from harness.research import ResearchStore
        path = Path(ROOT) / 'programs' / (_CURRENT_CANDIDATE_TAG.get() + '.py')
        ResearchStore(ROOT).record_evidence(_CURRENT_CANDIDATE_TAG.get(), 'prototype', {
            'code_sha256': hashlib.sha256(code.encode()).hexdigest(),
            'candidate_sha256': hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
            'returncode': out.returncode, 'scope': 'CPU prototype only; not mechanism verification'})
    body = (out.stdout or "") + (("\n[stderr]\n" + out.stderr) if out.stderr else "")
    if len(body) > MAX_OUTPUT_CHARS:
        body = body[:MAX_OUTPUT_CHARS] + "\n... [truncated]"
    return f"[prototype returncode={out.returncode}]\n" + (body.strip() or "(no output)")


def write_controlled_program(name: str, replacement: str) -> str:
    """Copy an eligible measured control and replace one declared class member."""
    from harness.research import ResearchStore
    from harness.session import experiment, CURRENT
    if not experiment() or name != CURRENT.get():
        raise ToolError("controlled writes require the current research candidate")
    store = ResearchStore(ROOT)
    card = store.get('cards', name)
    control = card.get('control_candidate') if card else None
    result = store.get('results', control) if control else None
    if not control or not result or not result.get('ok'):
        raise ToolError('record an eligible measured control before writing a controlled variant')
    source = Path(_resolve(f'programs/{control}.py')).read_text()
    tree = ast.parse(source)
    program = [n.value.id for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name)
               and any(isinstance(t, ast.Name) and t.id == 'PROGRAM' for t in n.targets)]
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and program and n.name == program[-1]]
    if len(classes) != 1:
        raise ToolError('control must define its PROGRAM class locally; use a complete WRITE_PROGRAM for other structures')
    target = card['change_target']
    attr = target[5:] if target.startswith('attr:') else None
    if not attr and target not in {'fit', 'score', 'adapt_loss', 'train_image_op'}:
        raise ToolError('unsupported controlled method')
    member = textwrap.dedent(replacement).strip() + '\n'
    nodes = ast.parse(member).body
    def matches(node):
        if attr:
            return isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == attr
        return isinstance(node, ast.FunctionDef) and node.name == target
    if len(nodes) != 1 or not matches(nodes[0]):
        raise ToolError('the replacement block must contain exactly the declared method or class attribute, with no imports or class wrapper')
    cls = classes[0]
    prior = [n for n in cls.body if matches(n)]
    if len(prior) > 1:
        raise ToolError('ambiguous repeated class member')
    lines = source.splitlines(keepends=True)
    if prior:
        node = prior[0]
        start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])]) - 1
        end = node.end_lineno
    else:
        start = end = cls.end_lineno
    rewritten = ''.join(lines[:start]) + textwrap.indent(member, ' ' * (cls.col_offset + 4)) + ''.join(lines[end:])
    return write_program(name, rewritten)


def open_family(key: str, offset: int = 0) -> str:
    """Open one method school: its claim, our findings, and its entries.

    The middle level of the knowledge base. Level 0 — the family cards in the
    task prompt — says which schools exist and which this workspace can build;
    this says what a school actually does and lists what is written about it;
    ``read_knowledge`` gives one entry in full.

    Deliberately **not** recorded as a retrieval of every member. The credit
    ledger exists so that "an entry never retrieved cannot have caused a delta"
    is checkable rather than assumed, and one call that stamps seventy entries
    as retrieved would end that. Opening a family shows titles; only
    ``search_knowledge`` and ``read_knowledge`` put an entry's content in front
    of the model, so only those count. The family open is logged under its own
    key so the browsing itself stays measurable.
    """
    from harness.knowledge import family_detail, record_family_open

    body = family_detail(key, offset=max(0, int(offset)))
    if body.startswith("no family "):
        return body
    record_family_open(key, _CURRENT_CANDIDATE_TAG.get())
    return body


def search_knowledge(query: str, limit: int = 6) -> str:
    """Search the knowledge base and record which entries were served.

    Retrieval is logged the moment it happens rather than when a program is
    written, because an entry that was read and then rejected is still an entry
    that had its chance. The counters would flatter the base otherwise.
    """
    from harness.knowledge import record_retrieval, search

    hits = search(query, limit=min(6, max(1, limit)))
    if not hits:
        return f"(no entries matched {query!r})"
    record_retrieval([e.id for e in hits], _CURRENT_CANDIDATE_TAG.get())
    from harness.source_library import entry_sources
    from harness.session import permits_tool
    rows = []
    for e in hits:
        anchors = entry_sources(e) if permits_tool('read_source') else []
        rows.append(e.summary(field_limit=320) + '\n  source: ' +
                    (json.dumps(anchors) if anchors else 'No pinned source exposed for this entry; do not claim source verification.'))
    return "\n\n".join(rows)


def read_knowledge(entry_id: str) -> str:
    """Read one knowledge entry in full."""
    from harness.knowledge import get, record_retrieval

    e = get(entry_id)
    if e is None:
        return f"(no entry with id {entry_id!r})"
    record_retrieval([e.id], _CURRENT_CANDIDATE_TAG.get())
    from harness.source_library import entry_sources
    from harness.session import permits_tool
    anchors = entry_sources(e) if permits_tool('read_source') else []
    return (
        f"[{e.id}] {e.title}  (source: {e.source})\n"
        f"problem: {e.problem}\nchanges: {e.changes}\n"
        f"depends on: {e.depends_on}\nreproduce: {e.reproduce}\n"
        f"fails when: {e.fails_when}\npaper: {e.paper}\nsource anchors: {json.dumps(anchors)}\n\n{e.body}"
    )


# Set by the outer loop so retrievals can be attributed to a session. A mutable
# single-element list keeps it importable without a global statement everywhere.
_CURRENT_CANDIDATE_TAG = ContextVar("candidate_tag", default="unattributed")


def list_source_repos() -> str:
    from harness.source_library import repositories, registered_repositories, registry_digest
    rows = registered_repositories()
    lines = [f"registry_sha256={registry_digest()}"]
    for name in repositories():
        row = rows.get(name)
        lines.append(name if row is None else
                     f"{name} | paper={row['paper_id']} | commit={row['commit']} | "
                     f"family={row['family']} | entry={row['source_entry']} | {row['compatibility']}")
    return "\n".join(lines)


def list_source_files(repo: str, offset: int = 0) -> str:
    from harness.source_library import files
    paths = files(repo)
    offset = max(0, int(offset))
    return "\n".join(paths[offset:offset+60]) + f"\n[{len(paths)} files; next offset {offset+60}]"


def read_source(repo: str, path: str, start: int = 1, limit: int = 80) -> str:
    from harness.source_library import read
    from harness.knowledge import record_retrieval
    start, limit = max(1, int(start)), min(80, max(1, int(limit)))
    path = Path(path).as_posix()
    body = read(repo, path, start, limit)
    from harness.session import experiment
    if experiment() and not body.startswith(("ERROR:", "REFUSED:")):
        from harness.research import ResearchStore
        registry = json.loads(open(os.path.join(ROOT, "knowledge/source_registry.json")).read())
        entry = next((r for r in registry["repositories"] if r["name"] == repo), {})
        ResearchStore(ROOT).source_read(_CURRENT_CANDIDATE_TAG.get(),
            {"repo": repo, "commit": entry.get("commit"), "file": path,
             "file_sha256": entry.get("file_sha256", {}).get(path), "start": start, "limit": limit,
             "returned_text_sha256": hashlib.sha256(body.encode()).hexdigest(),
             "status": "source_read_only_not_mechanism_verified"})
    record_retrieval([f"source:{repo}/{path}"], _CURRENT_CANDIDATE_TAG.get())
    return body


def set_session_tag(tag: str) -> None:
    _CURRENT_CANDIDATE_TAG.set(tag)
    from harness.session import CURRENT
    CURRENT.set(tag)


def record_research(**card) -> str:
    from harness.research import ResearchStore
    from harness.session import experiment
    if not experiment():
        raise ToolError("research cards require a prepared experiment")
    policy = experiment()['spec']['policy']
    if card.get('source_basis') == 'source' and not policy.get('sources'):
        raise ToolError('paper source access is disabled in this experiment')
    if card.get('source_basis') == 'literature' and not policy.get('literature'):
        raise ToolError('literature access is disabled in this experiment')
    from harness.knowledge import load_all
    ids = card.get("knowledge_ids", [])
    if isinstance(ids, list):
        known = {e.id for e in load_all(os.path.join(ROOT, "knowledge"))}
        if any(k not in known for k in ids):
            raise ToolError("knowledge_ids must be actual retrieved entry IDs, not family names or invented citations; use [] for an uncited control")
        ledger_path = Path(ROOT) / 'knowledge/credit.json'
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
        if any(_CURRENT_CANDIDATE_TAG.get() not in ledger.get(k, {}).get('candidates', []) for k in ids):
            raise ToolError('Read or search the cited knowledge_ids in this session before registering them.')
    return ResearchStore(ROOT).card(_CURRENT_CANDIDATE_TAG.get(), card)


@dataclass
class Tool:
    name: str
    fn: Callable[..., str]
    schema: dict[str, Any]


def _schema(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool("record_research", record_research, _schema(
            "record_research", "Register a falsifiable hypothesis before delivering code. Measurements are written only by the harness.",
            {**{k: {"type": "string"} for k in ("question", "hypothesis", "prediction", "falsifier", "change_target",
              "parent_candidate", "control_candidate", "limitations", "next_if_supported", "next_if_not_supported", "source_transfer")},
             "knowledge_ids": {"type": "array", "items": {"type": "string"}},
             "source_basis": {"type": "string", "enum": ["source", "literature", "experiment", "none"]}},
            ["question", "hypothesis", "prediction", "falsifier", "change_target", "parent_candidate", "control_candidate",
             "knowledge_ids", "limitations", "next_if_supported", "next_if_not_supported", "source_transfer"])),
        Tool("list_source_repos", list_source_repos, _schema(
            "list_source_repos", "List approved local paper source repositories.", {}, [])),
        Tool("list_source_files", list_source_files, _schema(
            "list_source_files", "List source files in a paper repository, 60 per page.",
            {"repo": {"type": "string"}, "offset": {"type": "integer"}}, ["repo"])),
        Tool("read_source", read_source, _schema(
            "read_source", "Read approved local paper source text; weights and data are unavailable.",
            {"repo": {"type": "string"}, "path": {"type": "string"},
             "start": {"type": "integer"}, "limit": {"type": "integer"}}, ["repo", "path"])),
        Tool("read_file", read_file, _schema(
            "read_file",
            "Read a numbered slice of a text file in the workspace.",
            {
                "path": {"type": "string", "description": "workspace-relative path"},
                "start": {"type": "integer", "description": "first line, 1-based"},
                "limit": {"type": "integer", "description": "how many lines"},
            },
            ["path"],
        )),
        Tool("list_dir", list_dir, _schema(
            "list_dir", "List a directory in the workspace.",
            {"path": {"type": "string"}}, [],
        )),
        Tool("grep", grep, _schema(
            "grep", "Search for a substring across workspace files.",
            {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"],
        )),
        Tool("run_python", run_python, _schema(
            "run_python",
            "Run a short Python prototype. The workspace is importable; use this "
            "to test a mechanism on real cached features before committing to it.",
            {"code": {"type": "string"}}, ["code"],
        )),
        # write_program is deliberately NOT advertised as a tool. It stays
        # importable because the content channel calls it, but offering it to
        # the model means the model uses it, and the model using it means one
        # write in four arrives with the code missing. Removing it from the
        # schema is what makes the reliable path the only path.
        Tool("open_family", open_family, _schema(
            "open_family",
            "Open one method school from the family cards in your task prompt: "
            "what it claims, what we have measured about it here, and the "
            "entries written about it grouped by method. Start here rather than "
            "with search_knowledge — an entry read without its school is an "
            "implementation detail of something nobody introduced.",
            {"key": {"type": "string", "description": "family key, e.g. reconstruction-residual"},
             "offset": {"type": "integer", "description": "entry offset, 24 per page"}},
            ["key"],
        )),
        Tool("search_knowledge", search_knowledge, _schema(
            "search_knowledge",
            "Search what is already known: ideas extracted from published work, "
            "and results this harness has already measured. Check here before "
            "proposing a mechanism — several families are already recorded as "
            "not working on this backbone.",
            {"query": {"type": "string"}, "limit": {"type": "integer"}},
            ["query"],
        )),
        Tool("read_knowledge", read_knowledge, _schema(
            "read_knowledge",
            "Read one knowledge entry in full, by id.",
            {"entry_id": {"type": "string"}}, ["entry_id"],
        )),
    ]
}


def _lenient_json(raw: str) -> dict:
    """Parse tool-call arguments, repairing the one error models actually make.

    Emitting a multi-line code block as a JSON string value with literal
    newlines instead of ``\\n`` is by far the most common malformed-call mode,
    and it is exactly the call a proposer makes when it is doing the right
    thing — writing a program. Rejecting it costs a whole turn to relearn JSON
    escaping, so unescaped control characters inside string literals are
    escaped here instead. Anything else still raises.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    out, in_str, escaped = [], False, False
    for ch in raw:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\":
            out.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            continue
        if in_str and ch in "\n\r\t":
            out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[ch])
            continue
        out.append(ch)
    return json.loads("".join(out))


def dispatch(name: str, arguments: str) -> str:
    """Run one tool call. Every failure returns text rather than raising.

    A refused or broken call is information the model can act on; an exception
    would end the session and discard everything it had built up.
    """
    from harness.session import permits_tool
    if not permits_tool(name):
        return "REFUSED: tool disabled by the experiment policy"
    tool = TOOLS.get(name)
    if tool is None:
        return f"ERROR: no such tool {name!r}. Available: {sorted(TOOLS)}"
    try:
        kwargs = _lenient_json(arguments) if arguments.strip() else {}
    except json.JSONDecodeError as exc:
        return f"ERROR: arguments were not valid JSON ({exc}). Received: {arguments[:400]}"
    try:
        # sys.stdout is process-global. Redirecting it here captures unrelated
        # scoring/proposer threads and can restore another session's buffer.
        # Tools return their payload; prototype subprocesses capture their own IO.
        result = tool.fn(**kwargs)
        return result if isinstance(result, str) else repr(result)
    except ToolError as exc:
        return f"REFUSED: {exc}"
    except TypeError as exc:
        return f"ERROR: bad arguments for {name}: {exc}"
    except Exception as exc:  # noqa: BLE001 - surfaced to the model on purpose
        return f"ERROR: {type(exc).__name__}: {exc}"
