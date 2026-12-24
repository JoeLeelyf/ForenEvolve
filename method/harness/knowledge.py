"""The knowledge base: what the field knows, and what this run has measured.

Two sources, one schema, one credit ledger.

``literature/``   ideas and modelling choices extracted from published work.
``observations/`` results this harness produced.

Both are written by hand today. An earlier version of this docstring said
observations were "appended automatically"; nothing appends them, and after 44
iterations there were six, all authored during the run. The promotion path a
literature entry is supposed to take — ``claimed`` to ``verified``, with
``verified_by`` naming the observation that tested it — is schema only: no code
writes either field, so all 394 literature entries are still ``claimed``. That
gap is the difference between an evidence base and an experience base, and it is
worth naming here rather than discovering from the numbers again.

Keeping them apart and scoring them the same way is the point. A proposer that
improves only when fed papers is a different claim from one that improves only
when fed its own history, and the two are separable here because every retrieval
is logged against the entry that served it.

The credit mechanism is ACE's (survey S13): each entry carries an id and
``helpful`` / ``harmful`` counters, the harness records which entries were
retrieved for a candidate, and the counters are updated once that candidate has
been scored. Two things follow that are otherwise assertions:

  * an entry never retrieved cannot have caused a delta — checkable, not assumed;
  * removing the literature source is a one-line ablation rather than a rewrite.

Entries are markdown with YAML front matter. Five fields are mandatory because
each one is a way a lesson goes wrong when it is missing — especially
``fails_when``, which is what stops a finding from being applied where it does
not hold.
"""

from __future__ import annotations

import json
import os
import re
import fcntl
import functools
import inspect
from dataclasses import dataclass, field
from typing import Iterable

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
KB_DIR = os.path.join(ROOT, "knowledge")
LEDGER = os.path.join(KB_DIR, "credit.json")

SOURCES = ("literature", "observations")

REQUIRED = ("problem", "changes", "depends_on", "reproduce", "fails_when")

# Verification state of a literature entry. The default is ``claimed`` and it
# stays there until we have run the thing ourselves.
#
# This is a schema-level rule rather than a reminder, because the failure it
# prevents is the expensive one: a proposer that treats a paper's reported
# number as ground truth will build on a result that may not hold on our data,
# our backbone, or our splits. Published AIGI numbers in particular are measured
# on benchmarks this project has already shown to be format- and
# resolution-confounded, so "reported 0.99" and "works here" are different
# claims.
STATUSES = ("claimed", "partial", "verified", "refuted")

# Two kinds of knowledge, kept apart because they answer different questions.
#   mechanism   - a modelling idea: what to compute, and why it should separate
#   engineering - a practice: augmentation, sampling, schedules, numerics
KINDS = ("mechanism", "engineering")


@dataclass
class Entry:
    """One piece of knowledge, from a paper or from our own runs."""

    id: str
    source: str
    title: str
    tags: list[str] = field(default_factory=list)
    kind: str = "mechanism"
    status: str = "claimed"
    paper: str = ""        # arXiv id or URL, for literature entries
    claimed: str = ""      # what the paper reports, explicitly not our measurement
    verified_by: str = ""  # observation entry id(s) that tested it
    family: str = ""       # explicit school; overrides inference when set
    problem: str = ""      # which failure it addresses
    changes: str = ""      # which object it changes: data / feature / head / loss / inference
    depends_on: str = ""   # what has to be true for it to apply
    reproduce: str = ""    # how to try it here
    fails_when: str = ""   # where it is known not to hold
    body: str = ""

    def summary(self, field_limit=None) -> str:
        tag = f"{self.source}/{self.kind}"
        head = f"[{self.id}] ({tag}, {self.status.upper()}) {self.title}"
        lines = [head, f"  changes: {self.changes}", f"  problem: {self.problem}"]
        lines += [f"  paper: {self.paper}", f"  depends on: {self.depends_on}",
                  f"  reproduce: {self.reproduce}"]
        if self.status == "claimed" and self.claimed:
            # Marked at every point of use, not just in the file. An unverified
            # number that travels without its label is how a claim becomes a fact.
            lines.append(f"  CLAIMED BY AUTHORS, NOT VERIFIED HERE: {self.claimed}")
        if self.fails_when:
            lines.append(f"  fails when: {self.fails_when}")
        return "\n".join(line if field_limit is None else line[:field_limit] for line in lines)

    def render(self) -> str:
        front = {
            "id": self.id,
            "title": self.title,
            "kind": self.kind,
            "status": self.status,
            "paper": self.paper,
            "claimed": self.claimed,
            "verified_by": self.verified_by,
            "family": self.family,
            "tags": self.tags,
            "problem": self.problem,
            "changes": self.changes,
            "depends_on": self.depends_on,
            "reproduce": self.reproduce,
            "fails_when": self.fails_when,
        }
        lines = ["---"]
        for k, v in front.items():
            if isinstance(v, list):
                lines.append(f"{k}: [{', '.join(v)}]")
            else:
                lines.append(f"{k}: {v}")
        lines.append("---")
        lines.append("")
        lines.append(self.body.strip())
        return "\n".join(lines) + "\n"


def _parse(path: str, source: str) -> Entry | None:
    with open(path) as f:
        text = f.read()
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        return None
    front: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            front[k.strip()] = v.strip()
    tags = [t.strip() for t in front.get("tags", "").strip("[]").split(",") if t.strip()]
    return Entry(
        id=front.get("id", os.path.basename(path).removesuffix(".md")),
        source=source,
        title=front.get("title", ""),
        tags=tags,
        kind=front.get("kind", "mechanism"),
        status=front.get("status", "claimed" if source == "literature" else "verified"),
        paper=front.get("paper", ""),
        claimed=front.get("claimed", ""),
        verified_by=front.get("verified_by", ""),
        family=front.get("family", ""),
        problem=front.get("problem", ""),
        changes=front.get("changes", ""),
        depends_on=front.get("depends_on", ""),
        reproduce=front.get("reproduce", ""),
        fails_when=front.get("fails_when", ""),
        body=m.group(2),
    )


def load_all(kb_dir: str = KB_DIR) -> list[Entry]:
    """Every entry on disk, from both sources."""
    out: list[Entry] = []
    for source in SOURCES:
        d = os.path.join(kb_dir, source)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".md"):
                continue
            e = _parse(os.path.join(d, name), source)
            if e is not None:
                out.append(e)
    return out


def search(query: str, kb_dir: str = KB_DIR, limit: int = 8) -> list[Entry]:
    """Bound repeated-keyword influence while retaining inspectable lexical search."""
    terms = set(t for t in re.split(r"\W+", query.lower()) if len(t) > 2)
    scored = []
    for e in load_all(kb_dir):
        hay = " ".join(
            [e.title, e.problem, e.changes, e.depends_on, e.fails_when,
             " ".join(e.tags), e.body]
        ).lower()
        tokens = set(re.split(r"\W+", hay))
        title = set(re.split(r"\W+", (e.id + ' ' + e.title + ' ' + ' '.join(e.tags)).lower()))
        score = len(terms & tokens) + 2 * len(terms & title)
        if score:
            scored.append((score, e))
    scored.sort(key=lambda p: (-p[0], p[1].id))
    return [e for _, e in scored[:limit]]


def family_index(kb_dir: str = KB_DIR) -> str:
    """Level 0: the schools, not the entries. Injected into every task prompt.

    Replaces the flat per-object listing, which failed in a way worth recording.
    It grouped 400 entries under five headings and, to stay inside the context
    window, showed ten per group — chosen by sorting on the id. The ``data``
    group holds 174 entries; the ten that made it were two observations and
    eight ``af-*``, because "af" sorts early. All 44 ``dda-*`` entries, the
    largest family in the corpus, were invisible unless the proposer happened to
    search for a word they contained.

    Alphabetical order is not a relevance ranking, and an index that silently
    drops 95% of its corpus is a worse failure than one that costs a few hundred
    more tokens. So this level does not list entries at all. It names the ten
    schools, says what each believes, and says whether this workspace can build
    it — which is the question that decides whether reading further is worth a
    turn. Entries are reached through ``open_family`` and ``search_knowledge``.

    Size is now independent of corpus size: adding a hundred entries changes the
    counts and nothing else.
    """
    from harness.families import FAMILIES, capabilities, family_of, status_of

    rows = load_all(kb_dir)
    if not rows:
        return "(knowledge base is empty)"
    caps = capabilities()
    counts: dict[str, int] = {}
    obs: dict[str, int] = {}
    for e in rows:
        k = family_of(e)
        counts[k] = counts.get(k, 0) + 1
        if e.source == "observations":
            obs[k] = obs.get(k, 0) + 1

    avail, blocked = [], []
    for f in FAMILIES:
        st, why = status_of(f, caps)
        (avail if st == "available" else blocked).append((f, why))

    out = [
        "USABLE HERE — the capability exists, you can build these today",
    ]
    for f, _ in avail:
        n, o = counts.get(f.key, 0), obs.get(f.key, 0)
        tail = f", {o} measured here" if o else ""
        out.append(f"  {f.key} ({n} entries{tail}) — {f.title}")
        out.append(f"      {f.gist}")
        from harness.session import experiment
        if f.note and not experiment():
            out.append(f"      LOCAL: {f.note}")
    out.append("")
    out.append("BLOCKED — the capability is missing, so do not propose these")
    for f, why in blocked:
        n = counts.get(f.key, 0)
        out.append(f"  {f.key} ({n} entries) — {f.title}; {why}")
        if f.key == "patch-memory" and caps.get("training_patch"):
            out.append("      T2 CAN use training-time patch losses (adapt_needs_patch); inference patch memory remains blocked.")
    out.append("")
    out.append(
        "`open_family(key)` gives that school's entries and what we have learned "
        "about it. `search_knowledge(query)` still searches every entry directly."
    )
    return "\n".join(out)


def family_detail(key: str, kb_dir: str = KB_DIR,
                  limit_per_method: int = 6, offset: int = 0) -> str:
    """Level 1: one school in full — its claim, our findings, and its entries.

    The level the old index had no equivalent of, and the reason a single entry
    so often could not be acted on. An entry says "AlignedForensics hpf_prob
    re-centers the Gaussian-blur residual before ImageNet normalisation"; it does
    not say what AlignedForensics is, that it belongs to the pairwise-alignment
    school, or that the school needs paired data this workspace does not have.
    Read alone it is a fact with nowhere to go.
    """
    from harness.families import capabilities, family_of, get_family, status_of

    fam = get_family(key)
    if fam is None:
        from harness.families import FAMILIES
        return (f"no family {key!r}. Known: "
                + ", ".join(f.key for f in FAMILIES))

    st, why = status_of(fam, capabilities())
    members = [e for e in load_all(kb_dir) if family_of(e) == key]
    ours = [e for e in members if e.source == "observations"]
    theirs = [e for e in members if e.source != "observations"]

    out = [
        f"# {fam.key} — {fam.title}",
        f"school: {fam.school}   status here: {st.upper()}"
        + (f" ({why})" if why else ""),
        "",
        "## What this school claims",
        fam.gist,
    ]
    from harness.session import experiment
    if fam.note and not experiment():
        out += ["", "## What we have found here", fam.note]
    if ours:
        out += ["", f"## Measured here ({len(ours)}) — these are results, not claims"]
        out += [f"  {e.id} — {e.title}" for e in ours]

    # Grouped by the method each entry came from, not listed flat. A school is
    # not homogeneous: `reconstruction-residual` holds DRCT, SDIE, DIRE and
    # AEROBLADE, which disagree about what to reconstruct with and how to
    # aggregate. Sixty-nine ids in one column hides that; the grouping is the
    # context an entry read on its own is missing.
    by_method: dict[str, list] = {}
    for e in sorted(theirs, key=lambda e: e.id)[offset:offset+24]:
        by_method.setdefault(e.id.split("-")[0], []).append(e)
    out += ["", f"## Published claims in this family ({len(theirs)}), "
                f"unverified here, grouped by method"]
    shown = 0
    for meth, es in sorted(by_method.items(), key=lambda kv: -len(kv[1])):
        out.append(f"  {meth} ({len(es)}):")
        for e in es:
            out.append(f"    {e.id} — {e.title[:70]}")
            shown += 1
    out += ["", f"Showing {shown} of {len(theirs)}. "
                f"Next page: open_family({key!r}, offset={offset+24}). "
                f"Open any with `read_knowledge(id)`."]
    return "\n".join(out)


def index(kb_dir: str = KB_DIR, max_per_group: int = 10) -> str:
    """A grouped table of contents, for injection into the task prompt.

    Lexical search only finds an entry when the query happens to share its
    wording, and the two vocabularies here do not overlap: a proposer searches
    in its own terms ("view combination", "overlap bucket") while the entries
    are written in the field's ("upsampling residual", "radial spectrum"). The
    result is entries that exist, are relevant, and are never seen.

    An index costs a few hundred tokens and removes the guessing: the model
    reads what is there, then retrieves by id. Kept as plain text rather than
    an embedding index so that "why was this never retrieved" stays answerable.
    """
    rows = load_all(kb_dir)
    if not rows:
        return "(knowledge base is empty)"

    # Entries name their object in free text ("feature + head", "data (training
    # -time augmentation)"), so the groups are normalised to the five objects a
    # program can actually change. Without this the index grows a heading per
    # entry and stops being an index.
    canon = ("data", "feature", "head", "loss", "inference")

    def bucket(e: "Entry") -> str:
        text = (e.changes or "").lower()
        # Primary object only. Most entries touch several things; grouping by
        # the full combination produced sixteen headings for thirty-five
        # entries, which is a list, not an index.
        for c in canon:
            if c in text:
                return c
        return "other"

    by_obj: dict[str, list[Entry]] = {}
    for e in rows:
        by_obj.setdefault(bucket(e), []).append(e)

    # Capped per group, and measured entries first. The collector adds roughly
    # ten entries an hour, so an uncapped index grows into the context window:
    # at 206 entries it was already 7,246 tokens of a 131,072 budget, and one
    # session died of exactly that. Observations outrank claims because they
    # were measured here; the rest stay reachable through search_knowledge.
    out = []
    for obj in sorted(by_obj):
        rows_in = sorted(
            by_obj[obj],
            key=lambda x: (x.source != "observations", x.id),
        )
        shown, hidden = rows_in[:max_per_group], rows_in[max_per_group:]
        out.append(f"{obj}:")
        for e in shown:
            mark = "obs" if e.source == "observations" else e.status[:4]
            out.append(f"  [{mark}] {e.id} — {e.title[:80]}")
        if hidden:
            out.append(f"  ... {len(hidden)} more, reachable via search_knowledge")
    return "\n".join(out)


def get(entry_id: str, kb_dir: str = KB_DIR) -> Entry | None:
    for e in load_all(kb_dir):
        if e.id == entry_id:
            return e
    return None


# ── Credit ─────────────────────────────────────────────────────────────────


def _load_ledger(path: str = LEDGER) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _locked_ledger(fn):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        bound = inspect.signature(fn).bind(*args, **kwargs)
        bound.apply_defaults()
        path = bound.arguments["path"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return fn(*args, **kwargs)
    return call


@_locked_ledger
def record_retrieval(entry_ids: Iterable[str], candidate: str,
                     path: str = LEDGER) -> None:
    """Note that a candidate was written while these entries were on screen."""
    led = _load_ledger(path)
    for eid in entry_ids:
        rec = led.setdefault(eid, {"retrieved": 0, "helpful": 0, "harmful": 0,
                                   "candidates": []})
        rec["retrieved"] += 1
        if candidate not in rec["candidates"]:
            rec["candidates"].append(candidate)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from harness.process_queue import atomic_json
    atomic_json(path, led)


@_locked_ledger
def record_family_open(key: str, candidate: str, path: str = LEDGER) -> None:
    """Note that a school was browsed, kept separate from entry retrievals.

    Stored under a ``family:`` prefix so it shares the ledger file without
    polluting the per-entry counters that ``never_retrieved`` reads.
    """
    led = _load_ledger(path)
    rec = led.setdefault(f"family:{key}", {"retrieved": 0, "helpful": 0,
                                           "harmful": 0, "candidates": []})
    rec["retrieved"] += 1
    if candidate not in rec["candidates"]:
        rec["candidates"].append(candidate)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    from harness.process_queue import atomic_json
    atomic_json(path, led)


@_locked_ledger
def settle(candidate: str, accepted: bool, path: str = LEDGER) -> None:
    """Assign credit once a candidate has been scored.

    Coarse by construction: an entry retrieved for an accepted candidate gets a
    point, one retrieved for a rejected candidate loses one. It cannot separate
    which of several retrieved entries did the work — only a per-entry ablation
    could — so the counters are a prior for retrieval order, not an attribution.
    """
    led = _load_ledger(path)
    for rec in led.values():
        if candidate in rec.get("candidates", []):
            settled = rec.setdefault("settled", [])
            if candidate in settled:
                continue
            rec["helpful" if accepted else "harmful"] += 1
            settled.append(candidate)
    from harness.process_queue import atomic_json
    atomic_json(path, led)


def never_retrieved(path: str = LEDGER, kb_dir: str = KB_DIR) -> list[str]:
    """Entries no candidate has ever seen. These cannot have caused anything."""
    led = {k for k in _load_ledger(path) if not k.startswith("family:")}
    return [e.id for e in load_all(kb_dir) if e.id not in led]


# ---------------------------------------------------------------------------
# Writing back what the run measured.
#
# The docstring at the top of this module named the gap and then the gap stayed
# open for another 206 sessions: nothing appended to `observations/`, nothing
# wrote `status` or `verified_by`, and after the v2.3 run the ledger held 980
# retrievals with helpful=0 and harmful=0 while all 830 literature entries were
# still `claimed`. A session could therefore read a paper, build on it, measure
# a result, and leave no trace that the measurement had happened -- which is how
# three v2.3 sessions came to cite a patch mechanism as "saturated" when the
# branch was never executed.
#
# What is written here is deliberately narrow. Only a source-matched single-method
# comparison produces an observation, because only that isolates the change; the
# entry records the delta and the control, not a verdict about the literature.


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:70] or "observation"


def write_observation(candidate: str, card: dict, row: dict, kb_dir: str = KB_DIR) -> str | None:
    """Record one matched-control measurement as an observation entry.

    Returns the entry id, or None when the comparison was not matched -- an
    exploratory candidate changed more than one thing and its delta cannot be
    attributed, so writing it as an observation would manufacture evidence.
    """
    if row.get("comparison") != "source_matched_single_method":
        return None
    control = (card or {}).get("control_candidate") or ""
    target = (card or {}).get("change_target") or "unspecified"
    deltas = row.get("control_deltas") or {}
    if not control or not deltas:
        return None

    lead = deltas.get("objective", deltas.get("xdev_joint"))
    direction = ("no measurable change" if lead is None or abs(lead) < 5e-4
                 else "improved" if lead > 0 else "regressed")
    eid = f"obs-{_slug(candidate)}-{_slug(target)}"
    surface = row.get("control_surface_deltas") or {}

    entry = Entry(
        id=eid,
        title=f"{target} against {control}: {direction}",
        kind="measurement",
        source="observations",
        status="verified",
        paper="",
        claimed="",
        verified_by=candidate,
        family="",
        tags=["observation", _slug(target), row.get("tier", "")],
        problem=str((card or {}).get("question", ""))[:600],
        changes=target,
        depends_on=(f"Tier {row.get('tier', '?')} on this experiment's training rows and "
                    f"backbone. Control {control}; single seed."),
        reproduce=(f"Take {control} and change only {target}; everything else is "
                   f"preserved byte-for-byte and checked by AST before GPU work."),
        fails_when=("Single seed and a single matched pair. The feedback surface is "
                    "adaptively selected, so a gain here is a selection result, not a "
                    "generalisation estimate. Deltas below about 0.002 are inside the "
                    "spread of the top candidates and should be read as no change."),
        body="\n".join([
            f"Hypothesis on record before measurement: {str((card or {}).get('hypothesis',''))[:800]}",
            f"Prediction: {str((card or {}).get('prediction',''))[:600]}",
            f"Falsifier: {str((card or {}).get('falsifier',''))[:600]}",
            "",
            f"Measured deltas against {control}: "
            + ", ".join(f"{k} {v:+.4f}" for k, v in sorted(deltas.items())
                        if isinstance(v, (int, float))),
            (f"Per-dimension: {json.dumps(surface, sort_keys=True)}" if surface else ""),
            f"Selection outcome: {row.get('outcome')}; promoted: {bool(row.get('promoted'))}.",
            "",
            "The prediction is recorded above so this entry can be read against it. "
            "Acceptance is a selection event, not confirmation of the mechanism.",
        ]),
    )
    out = os.path.join(kb_dir, "observations")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, eid + ".md"), "w") as fh:
        fh.write(entry.render())
    return eid


def mark_tested(entry_ids: Iterable[str], observation_id: str, supported: bool,
                kb_dir: str = KB_DIR) -> list[str]:
    """Move cited literature entries off `claimed` once something has tested them.

    ``tested`` rather than ``verified``: one matched pair at one seed on an
    adaptively selected surface is evidence that the mechanism was tried here and
    what happened, not that the paper's claim holds. ``verified_by`` names the
    observation so the chain is followable, and the original ``claimed`` text is
    left untouched.
    """
    moved = []
    for eid in entry_ids or ():
        path = os.path.join(kb_dir, "literature", f"{eid}.md")
        if not os.path.exists(path):
            continue
        e = _parse(path, "literature")
        if e is None:
            continue
        e.status = "tested-supported" if supported else "tested-unsupported"
        seen = [v for v in e.verified_by.split(",") if v.strip()]
        if observation_id not in seen:
            seen.append(observation_id)
        e.verified_by = ",".join(seen)
        with open(path, "w") as fh:
            fh.write(e.render())
        moved.append(eid)
    return moved
