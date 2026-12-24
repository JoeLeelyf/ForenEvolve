"""Run-local, transactional research records. Model claims never become measurements."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import fcntl
import json
import math
import re
from pathlib import Path
import sqlite3
import time

CARD_FIELDS = {"question", "hypothesis", "prediction", "falsifier", "change_target",
               "parent_candidate", "control_candidate", "knowledge_ids", "limitations",
               "next_if_supported", "next_if_not_supported", "source_transfer"}
OPTIONAL_CARD_FIELDS = {"source_basis"}


def finite_record(value):
    if isinstance(value, dict):
        return {k: finite_record(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_record(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


class ResearchStore:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / ".runtime/research.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with (self.path.parent / 'research-init.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.connect() as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript("""
                CREATE TABLE IF NOT EXISTS assignments(name TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS cards(name TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS results(name TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS publications(name TEXT PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, name TEXT, kind TEXT, body TEXT, at REAL);
                CREATE TABLE IF NOT EXISTS reservations(name TEXT PRIMARY KEY, tokens INTEGER, seconds REAL,
                    actual_tokens INTEGER, actual_seconds REAL, status TEXT);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, table, name):
        if table not in {"assignments", "cards", "results", "publications"}:
            raise ValueError("unknown record type")
        with self.connect() as db:
            row = db.execute(f"SELECT body FROM {table} WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else None

    def all(self, table):
        if table not in {"assignments", "cards", "results", "publications"}:
            raise ValueError("unknown record type")
        with self.connect() as db:
            return {k: json.loads(v) for k, v in db.execute(f"SELECT name,body FROM {table} ORDER BY name")}

    def assign(self, name, assignment):
        old = self.get("assignments", name)
        if old is not None and old != assignment:
            raise ValueError("assignment changed during resume")
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO assignments VALUES (?,?)", (name, json.dumps(assignment)))

    def card(self, name, body):
        assignment = self.get("assignments", name)
        if assignment is None or self.get("results", name) is not None:
            raise ValueError("research card has no active assignment")
        if not CARD_FIELDS <= set(body) or set(body) - CARD_FIELDS - OPTIONAL_CARD_FIELDS:
            raise ValueError(f"research card fields must be {sorted(CARD_FIELDS)}")
        for key, value in body.items():
            if key == "knowledge_ids":
                if not isinstance(value, list) or len(value) > 12 or any(not isinstance(v, str) for v in value):
                    raise ValueError("knowledge_ids must be a short list")
            elif not isinstance(value, str) or len(value) > 1600:
                raise ValueError(f"invalid {key}")
        for key in ("question", "hypothesis", "prediction", "falsifier", "next_if_not_supported"):
            if not body[key].strip():
                raise ValueError(f"{key} cannot be empty")
        for key in ("parent_candidate", "control_candidate"):
            if body[key] and self.get("results", body[key]) is None:
                raise ValueError(f"{key} must have completed in this experiment")
        control = body["control_candidate"]
        if control:
            result = self.get("results", control)
            if not (self.root / "programs" / (control + ".py")).is_file() or not result.get("ok"):
                raise ValueError("control_candidate needs existing source and a successful measurement; "
                                 "keep the failed parent as evidence, and use control_candidate='' for exploration")
        expected = assignment.get("parent", "")
        if expected and body["parent_candidate"] != expected:
            raise ValueError("continue the assigned parent and address its evidence")
        if assignment.get("strategy") == "global_local":
            if control:
                control_tier = self.get('results', control).get('tier') or self.get('assignments', control).get('tier')
                if assignment.get('tier') and control_tier != assignment['tier']:
                    raise ValueError(f"control is {control_tier}, but this slot requires {assignment['tier']}. "
                                     "Cross-tier recipes are component references, not strict controls. "
                                     "Use control_candidate='' for this exploration and declare the assigned tier.")
            if body.get("source_basis") not in {"source", "literature", "experiment", "none"}:
                raise ValueError("source_basis must be source, literature, experiment or none")
            if body.get("source_basis") == "source" and not self.source_evidence(name):
                raise ValueError("read_source must establish an actual source anchor before claiming source transfer")
            if assignment.get("mode") == "controlled" and control != assignment["control"]:
                raise ValueError("this research slot must test the assigned executable control; rejected scores are valid controls")
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO cards VALUES (?,?)", (name, json.dumps(body)))
            db.execute("INSERT INTO events(name,kind,body,at) VALUES (?,?,?,?)", (name, "hypothesis", json.dumps(body), time.time()))
        return "Research card recorded as a hypothesis, not verified evidence."

    def publish(self, name, row):
        """Record ordered selection separately from immutable worker measurements."""
        body = {k: row.get(k) for k in ("outcome", "promoted", "promotion_refused", "duplicate_of")}
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO publications VALUES (?,?)", (name, json.dumps(body)))

    def delivery_contract(self, name):
        assignment, card = self.get("assignments", name), self.get("cards", name)
        if not assignment or assignment.get("strategy") != "global_local":
            return True, "legacy delivery contract"
        if not card:
            return False, "Record the research card before delivery."
        if card.get("source_basis") == "source" and not self.source_evidence(name):
            return False, "Source transfer needs an actual read_source anchor; literature-only ideas must say source_basis=literature."
        control = card.get("control_candidate")
        if control and not controlled_change(self.root / "programs" / (control + ".py"),
                                            self.root / "programs" / (name + ".py"), card["change_target"]):
            if assignment.get('mode') != 'controlled':
                return True, "Exploratory comparison only: the declared reference differs in more than change_target; no matched-control claim is supported."
            return False, ("Named control does not match a single-method change. Read its complete source, preserve all other "
                           "methods, imports and configuration, and change only change_target. Use attr:NAME for one class "
                           "configuration attribute. Exploratory slots may clear the control; controlled slots must retain it.")
        return True, "research delivery contract passed"

    def complete(self, name, result):
        if self.get("assignments", name) is None:
            raise ValueError("result without assignment")
        if result.get("ok") is True:
            for key in ("auc", "bacc", "joint", "xdev_joint", "xdev_mean"):
                if not isinstance(result.get(key), (float, int)) or not math.isfinite(result[key]):
                    raise ValueError(f"required selection metric is nonfinite: {key}")
        # An unavailable optional diagnostic is missing evidence, not an invalid
        # detector. Required selection metrics above still fail closed.
        result = finite_record(result)
        with self.connect() as db:
            inserted = db.execute("INSERT OR IGNORE INTO results VALUES (?,?)", (name, json.dumps(result, allow_nan=False)))
            if inserted.rowcount:
                evidence = {"evidence_id": name, "scope": "this experiment and exact candidate source",
                            "experiment_id": result.get("experiment_id"),
                            "outcome": result.get("outcome"), "error": result.get("error"),
                            "mechanism_status": "pending", "supersedes": None}
                db.execute("INSERT INTO events(name,kind,body,at) VALUES (?,?,?,?)",
                           (name, "measurement", json.dumps(evidence), time.time()))
        # Replayed completion never overwrites the originally committed evidence.
        return self.get("results", name)

    def source_read(self, name, anchor):
        self.record_evidence(name, 'source_read', anchor)

    def record_evidence(self, name, kind, body):
        if kind not in {'source_read', 'prototype', 'delivery_binding'}:
            raise ValueError('unsupported evidence kind')
        if self.get("assignments", name) is None:
            return
        with self.connect() as db:
            db.execute("INSERT INTO events(name,kind,body,at) VALUES (?,?,?,?)",
                       (name, kind, json.dumps(body), time.time()))

    def source_evidence(self, name):
        with self.connect() as db:
            return [json.loads(r[0]) for r in db.execute(
                "SELECT body FROM events WHERE name=? AND kind='source_read' ORDER BY id", (name,))]

    def reserve(self, name, token_cap, seconds_cap, total_tokens, total_seconds):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM reservations WHERE name=?", (name,)).fetchone():
                return True
            used = db.execute("SELECT COALESCE(SUM(COALESCE(actual_tokens,tokens)),0), "
                              "COALESCE(SUM(COALESCE(actual_seconds,seconds)),0) FROM reservations").fetchone()
            if used[0] + token_cap > total_tokens or used[1] + seconds_cap > total_seconds:
                return False
            db.execute("INSERT INTO reservations VALUES (?,?,?,NULL,NULL,'reserved')", (name, token_cap, seconds_cap))
        return True

    def charge(self, name, tokens=None, seconds=None):
        with self.connect() as db:
            if tokens is not None:
                db.execute("UPDATE reservations SET actual_tokens=? WHERE name=?", (tokens, name))
            if seconds is not None:
                db.execute("UPDATE reservations SET actual_seconds=?,status='complete' WHERE name=?", (seconds, name))

    def costs(self):
        with self.connect() as db:
            row = db.execute("SELECT COUNT(*), COALESCE(SUM(actual_tokens),0), COALESCE(SUM(actual_seconds),0), "
                             "COALESCE(SUM(COALESCE(actual_tokens,tokens)),0), COALESCE(SUM(COALESCE(actual_seconds,seconds)),0) "
                             "FROM reservations").fetchone()
        return dict(zip(("reservations", "charged_tokens", "charged_worker_seconds", "tokens_with_reservations", "seconds_with_reservations"), row))

    def memory(self, slot, policy, feedback, strategy="local_v2", tier=None):
        if not policy["history"]:
            return {"history": "withheld", "observations": []}
        if strategy == "global_local":
            return self.global_memory(slot, policy, feedback, tier)
        assignments, cards, results = self.all("assignments"), self.all("cards"), self.all("results")
        out = []
        for name, result in results.items():
            a = assignments[name]
            if policy["research"] and a["slot"] != slot:
                continue
            row = {"candidate": name, "question_id": a["question_id"]}
            row["program_available"] = (self.root / "programs" / (name + ".py")).is_file()
            if policy["research"]:
                row["hypothesis"] = cards.get(name, {})
            if feedback != "none":
                row.update({k: result.get(k) for k in ("outcome", "error", "joint", "preflight")})
                if row.get("error"):
                    row["error"] = re.sub(r"/(?:mnt|home|root|tmp)/[^\s'\"]+", "<runtime-path>", str(row["error"]))
                if feedback == "aggregate":
                    row["xdev_joint"] = result.get("xdev_joint")
                elif row.get("outcome") in {"accepted", "rejected", "duplicate"}:
                    row["outcome"] = "scored"
            if policy["observations"]:
                row["observation"] = (
                    "Implementation failed under this experiment contract; this does not refute the literature."
                    if result.get("outcome") == "failed" else
                    "Candidate-level selection result only; mechanism support requires matched controls and repeat seeds.")
                error = str(result.get("error", ""))
                for signature, lesson in (
                    ("median CUDA", "Use a deterministic sort/select implementation; do not disable deterministic algorithms."),
                    ("device type tensor to numpy", "Keep differentiable operations in torch; convert metadata explicitly outside the gradient path."),
                    ("does not require grad", "Check torch.enable_grad during fitting and verify gradients reach the intended features/parameters."),
                    ("hard wall timeout", "Reduce the declared compute cost before repeating the expensive candidate."),
                    ("LABEL LEAK", "score must use features only; evaluated labels cannot select transformations."),
                    ("BATCH DEPENDENCE", "Fit calibration on training rows and apply frozen per-image transformations."),
                    ("unknown LoRA plan fields", "Only r, alpha, dropout, targets, epochs, lr, batch_size and rows are LoRA plan fields."),
                    ("same device", "Move fitted parameters to the scoring tensor device; CPU prototypes do not establish GPU compatibility."),
                    ("not defined", "Import dependencies at module scope and execute fit and score, not only an import check."),
                ):
                    if signature in error:
                        row["engineering_constraint"] = lesson
            out.append(row)
        return {"completed_experiments": len(results), "recent": out[-4:]}

    def global_memory(self, slot, policy, feedback, tier=None):
        assignments, cards, results = self.all("assignments"), self.all("cards"), self.all("results")
        published = self.all("publications")
        canonical, duplicates = {}, {}
        for name, result in results.items():
            if result.get("ok") and result.get("fingerprint"):
                first = canonical.setdefault(result["fingerprint"], name)
                if first != name:
                    duplicates[name] = first
        metric = lead_metric(results, feedback)

        def brief(name, local=False):
            result, a = results[name], assignments[name]
            available = (self.root / "programs" / (name + ".py")).is_file()
            row = {"candidate": name, "tier": a.get("tier", result.get("tier")),
                   "program_available": available}
            if feedback != "none":
                measured = result.get("ok") is True
                row.update(measurement_status="scored" if measured else result.get("outcome", "unknown"),
                           control_eligible=measured and available and (tier is None or row['tier'] == tier),
                           control_tier=row['tier'],
                           metrics={k: result.get(k) for k in ("auc", "bacc", "joint")})
                if result.get('scope'):
                    row['measurement_scope'] = str(result['scope'])[:300]
                if feedback == "aggregate":
                    row["metrics"].update({k: result.get(k) for k in ("xdev_joint", "xdev_mean")})
                    # The objective, broken out per dimension with identities
                    # removed. Until v3 a session saw one scalar and could tell
                    # that a candidate was worse but not where, so it had nothing
                    # to form a hypothesis about except the program text -- which
                    # is most of why the search reads as parameter nudging. The
                    # names are positional; what a dimension measures is not
                    # disclosed, because a search told which axis it is graded on
                    # can special-case that axis.
                    if result.get("objective") is not None:
                        row["metrics"]["objective"] = result.get("objective")
                    if result.get("surface"):
                        row["surface"] = result["surface"]
                    row["selection"] = published.get(name, {"outcome": result.get("outcome"), "publication": "pending"})
                if name in duplicates:
                    row["duplicate_prediction_of"] = duplicates[name]
                if result.get("error"):
                    row["error"] = re.sub(r"/(?:mnt|home|root|tmp)/[^\s'\"]+", "<runtime-path>", str(result["error"]))[-600:]
                if result.get("failure_frames"):
                    row["failure_frames"] = result["failure_frames"]
                if (result.get('preflight') or {}).get('mechanism_warnings'):
                    row['mechanism_warnings'] = result['preflight']['mechanism_warnings']
                if available:
                    row["recipe"] = program_recipe(self.root / "programs" / (name + ".py"))
            if policy["research"]:
                card = cards.get(name, {})
                fields = ("question", "hypothesis", "change_target", "control_candidate")
                if local:
                    fields += ("prediction", "falsifier", "limitations", "next_if_supported", "next_if_not_supported")
                row["question_id"] = a.get("question_id")
                row["hypothesis_not_verified"] = {k: str(card.get(k, ""))[:400] for k in fields}
                if feedback != "none" and result.get("comparison") == "source_matched_single_method":
                    control = results.get(card.get("control_candidate"), {})
                    keys = ("auc", "bacc", "joint") + (("xdev_joint", "xdev_mean", "objective")
                                                       if feedback == "aggregate" else ())
                    row["control_deltas"] = {k: result[k] - control[k] for k in keys
                                             if isinstance(result.get(k), (int, float)) and isinstance(control.get(k), (int, float))}
                    # Per-dimension deltas against the matched control. This is
                    # the diagnostic a controlled comparison was supposed to
                    # produce and never did: the card said which method changed,
                    # the archive said the aggregate moved 0.0008, and nothing
                    # said which part of the surface moved.
                    cs, ks = (result.get("surface") or {}), (control.get("surface") or {})
                    if cs and ks:
                        row["control_surface_deltas"] = {
                            "generalization": {k: round(v - ks.get("generalization", {}).get(k, v), 4)
                                               for k, v in (cs.get("generalization") or {}).items()},
                            "robustness": {k: round(v - (ks.get("robustness", {}).get("dims") or {}).get(k, v), 4)
                                           for k, v in ((cs.get("robustness") or {}).get("dims") or {}).items()},
                        }
                    row["evidence_scope"] = "single seed, source-matched comparison; no causal or literature verification"
                if policy["sources"]:
                    row["source_read_count"] = len(self.source_evidence(name))
            if policy["observations"] and feedback != "none":
                row["interpretation_rule"] = (
                    "Execution failure does not refute a mechanism; repair the contract first."
                    if not result.get("ok") else
                    "A rejected measured candidate remains an executable control. Acceptance is not mechanism verification.")
            return row

        local_names = [n for n in results if not policy["research"] or assignments[n]["slot"] == slot]
        memory = {"completed_experiments": len(results),
                  "recent": [brief(n, True) for n in local_names[-4:]]}
        if feedback == "none":
            return memory
        eligible = [n for n, r in results.items() if r.get("ok") and isinstance(r.get(metric), (int, float))
                    and (self.root / "programs" / (n + ".py")).is_file() and n not in duplicates]
        ranked = sorted(eligible, key=lambda n: (-results[n][metric], n))
        memory["global_best_observed"] = [brief(n) for n in ranked[:3]]
        memory["tier_best"] = {}
        for recipe_tier in ("T0", "T1", "T2"):
            best = next((n for n in ranked if assignments[n].get("tier", results[n].get("tier")) == recipe_tier), None)
            if best:
                memory["tier_best"][recipe_tier] = brief(best)
        if feedback == "aggregate":
            lineage = [n for n in published if published[n].get("promoted") and n in results]
            memory["promotion_lineage"] = [brief(n) for n in lineage[-6:]]
            memory["current_frontier"] = brief(lineage[-1]) if lineage else None
            if lineage:
                from meta_harness import XDEV_TOLERANCE, DEV_FLOOR_TOLERANCE
                floor = max(results[n]['xdev_mean'] for n in lineage)
                current = results[lineage[-1]]
                memory['promotion_requirements'] = dict(
                    xdev_joint_above=current['xdev_joint'],
                    xdev_mean_at_least=floor-XDEV_TOLERANCE,
                    dev_joint_at_least=current['joint']-DEV_FLOOR_TOLERANCE,
                    note='Worker acceptance is not promotion. Pending results still need these unchanged gates.')
                if ranked:
                    high_auc = max(ranked, key=lambda n: results[n]['xdev_mean'])
                    memory['high_auc_reference'] = brief(high_auc)
        if policy["research"] and local_names:
            question = assignments[local_names[-1]]["question_id"]
            members = [n for n in local_names if assignments[n]["question_id"] == question]
            best = next((n for n in ranked if n in members), None)
            memory["question_anchor"] = brief(best, True) if best else brief(members[0], True)
        if policy["observations"]:
            memory["duplicate_predictions"] = [{"candidate": n, "same_as": duplicates[n]}
                                                for n in list(duplicates)[-8:]]
        return memory

    def continuation(self, slot, tier, iteration, policy, feedback, max_depth,
                     explore_slots=None):
        """Choose work from completed evidence; never infer mechanism truth from acceptance."""
        assignments, cards, results = self.all("assignments"), self.all("cards"), self.all("results")
        names = [n for n, a in assignments.items() if a["slot"] == slot and a.get("iteration", 0) < iteration]
        initial = {"parent": "", "control": "", "mode": "explore", "question_id": f"{tier}_s{slot}_q{iteration}",
                   "decision_reason": "Open exploration with global recipes and allowed capabilities."}
        # Which slots are memoryless. This was `not slot % 2` -- slot parity --
        # and the cost was measured: slots 0, 2 and 4 ran 40 of 40 sessions in
        # explore mode with no parent and no question stream, so 123 of 207
        # sessions carried no memory at all, while four of the five frontier
        # moves came from slot 1 alone. Three restart slots out of six was never
        # a decision, it was the parity of the loop index.
        explore = ({0} if explore_slots is None else set(explore_slots))
        if not policy["research"] or slot in explore or not names:
            return initial
        parent = names[-1]
        if parent not in results:
            return None
        previous, card = results[parent], cards.get(parent, {})
        current = {**initial, "parent": parent, "question_id": assignments[parent]["question_id"]}
        if not previous.get("ok"):
            return {**current, "mode": "repair", "decision_reason": "Parent has no completed score. Repair implementation; do not reject its mechanism."}
        metric = lead_metric(results, feedback)
        members = [n for n in names if n in results and assignments[n]["question_id"] == current["question_id"]]
        scored = [n for n in members if results[n].get("ok") and isinstance(results[n].get(metric), (int, float))]
        best = max(scored, key=lambda n: results[n][metric]) if scored else parent
        # A checkpoint is evidence-conditioned: improvement retains a question;
        # repeated unproductive measurements open a new one without erasing history.
        if len(members) >= max_depth and best not in members[-max_depth+1:] and max_depth > 1:
            return {**initial, "parent": parent, "mode": "pivot",
                    "decision_reason": "No new best over the question checkpoint; revisit a global recipe or another mechanism. Prior evidence is retained."}
        fp = previous.get("fingerprint")
        duplicate = fp and any(n < parent and r.get("ok") and r.get("fingerprint") == fp for n, r in results.items())
        if duplicate:
            return {**current, "mode": "revise", "decision_reason": "Parent repeats an existing prediction vector; change a consequential operation, not an inert parameter."}
        if previous.get("comparison") != "source_matched_single_method" and (self.root / "programs" / (parent + ".py")).is_file():
            return {**current, "mode": "controlled", "control": parent,
                    "decision_reason": "Test one method or configuration attribute against the measured parent, including rejected parents. Read and preserve the remaining source."}
        return {**current, "mode": "continue", "decision_reason":
                "Inspect measured control deltas and the registered falsifier; choose the next test. Neither branch is automatically declared supported.",
                "proposed_next_tests": {k: card.get(k, "") for k in ("next_if_supported", "next_if_not_supported")}}



def lead_metric(results, feedback):
    """Which score ranks candidates: the v3 objective when the run has one.

    Named once rather than inlined twice. Both call sites read `xdev_joint`,
    which averaged every collection equally -- five of nine saturated -- so the
    parent a question stream continued from, and the recipe a session was shown
    as best, were both chosen by a number with no headroom left in it.
    """
    if feedback != "aggregate":
        return "joint"
    if any(isinstance(r.get("objective"), (int, float)) for r in results.values()):
        return "objective"
    return "xdev_joint"


def program_recipe(path):
    """Small static index of declared operations; does not execute candidate code."""
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError):
        return {"source_parseable": False}
    methods = sorted({n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                      and n.name in {"fit", "score", "adapt_loss", "train_image_op"}})
    attrs = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"views", "lora_plan", "synth_plan", "adapt_needs_patch"}:
                    try:
                        value = ast.literal_eval(node.value)
                        json.dumps(value, allow_nan=False)
                        attrs[target.id] = value
                    except (ValueError, TypeError):
                        attrs[target.id] = "dynamic: inspect source"
    return {"declared_methods": methods, "declared_config": attrs}


def controlled_change(parent, child, target):
    """Conservative source check; successful check is not a causal proof."""
    attribute = target[5:] if target.startswith("attr:") else None
    if target not in {"fit", "score", "adapt_loss", "train_image_op"} and not (attribute and attribute.isidentifier()):
        return False
    if not Path(parent).is_file() or not Path(child).is_file():
        return False

    def body(path):
        tree = ast.parse(Path(path).read_text())
        classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
        class Normalise(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id in classes:
                    node.id = "Candidate"
                return node
            def visit_ClassDef(self, node):
                node.name = "Candidate"
                if attribute:
                    node.body = [n for n in node.body if not (isinstance(n, ast.Assign) and
                                 len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == attribute)]
                self.generic_visit(node)
                return node
            def visit_FunctionDef(self, node):
                if node.name == target:
                    return None
                self.generic_visit(node)
                return node
            def visit_Expr(self, node):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return None
                return self.generic_visit(node)
        return ast.dump(Normalise().visit(tree), include_attributes=False)
    def changed_method(path):
        tree = ast.parse(Path(path).read_text())
        if attribute:
            nodes = [n for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) for n in cls.body
                     if isinstance(n, ast.Assign) and len(n.targets) == 1
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == attribute]
        else:
            nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == target]
        return [ast.dump(n, include_attributes=False) for n in nodes]
    try:
        return body(parent) == body(child) and changed_method(parent) != changed_method(child)
    except (OSError, SyntaxError):
        return False
