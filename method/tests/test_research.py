import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness.experiment import validate, digest, verify_workspace
from harness.research import ResearchStore, controlled_change, CARD_FIELDS
from harness import session

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


class ResearchTests(unittest.TestCase):
    def spec(self):
        return json.loads((HERE / "fixtures/spec_research_v2.json").read_text())

    def test_spec_rejects_silent_fallbacks(self):
        original = self.spec()
        validate(original)
        variants = []
        v = copy.deepcopy(original); v["extra"] = True; variants.append(v)
        v = copy.deepcopy(original); v["dataset"]["backbone"] = "unknown"; variants.append(v)
        v = copy.deepcopy(original); v["policy"]["history"] = False; variants.append(v)
        v = copy.deepcopy(original); v["feedback"] = "none"; variants.append(v)
        v = copy.deepcopy(original); v["dataset"]["train_rows"] = 19999; variants.append(v)
        v = copy.deepcopy(original); v["proposers"][0]["api_key"] = "secret"; variants.append(v)
        for variant in variants:
            with self.assertRaises(ValueError):
                validate(variant)

    def test_experiment_identity_changes_for_each_ablation(self):
        a, b = self.spec(), self.spec()
        for key, value in (("seed", 1), ("feedback", "dev"), ("slots", ["T0"] * 6)):
            b = copy.deepcopy(a); b[key] = value
            self.assertNotEqual(digest(a), digest(b))

    def test_resume_rejects_changed_python_environment_before_loading_assets(self):
        with patch('harness.experiment.dependency_versions', return_value={'torch': 'different'}):
            with self.assertRaisesRegex(ValueError, 'Python environment changed'):
                verify_workspace('/nonexistent', {'release': {'dependencies': {'torch': 'frozen'}}})

    def test_research_is_replayable_and_cannot_invent_measurements(self):
        with tempfile.TemporaryDirectory() as td:
            s = ResearchStore(td)
            s.assign("first", {"slot": 1, "question_id": "q1", "parent": ""})
            card = {k: "test" for k in CARD_FIELDS}
            card.update(parent_candidate="", control_candidate="", knowledge_ids=[])
            s.card("first", card)
            s.complete("first", {"outcome": "failed", "error": "shape"})
            s.complete("first", {"outcome": "accepted", "joint": .99})
            self.assertEqual(ResearchStore(td).get("results", "first")["outcome"], "failed")
            with self.assertRaises(ValueError):
                s.card("first", card)
            s.assign("second", {"slot": 1, "question_id": "q1", "parent": "first"})
            with self.assertRaises(ValueError):
                s.card("second", card)
            card["parent_candidate"] = "first"
            s.card("second", card)
            memory = s.memory(1, self.spec()["policy"], "aggregate")
            self.assertEqual(memory["recent"][0]["error"], "shape")
            self.assertIn("does not refute", memory["recent"][0]["observation"])

    def test_concurrent_budget_reservations_never_overspend(self):
        with tempfile.TemporaryDirectory() as td:
            s = ResearchStore(td)
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(lambda i: s.reserve(str(i), 100, 50, 300, 150), range(8)))
            self.assertEqual(sum(results), 3)
            winner = next(str(i) for i, ok in enumerate(results) if ok)
            self.assertTrue(s.reserve(winner, 100, 50, 300, 150))
            s.charge(winner, tokens=10, seconds=0)
            self.assertFalse(s.reserve("new", 100, 50, 300, 150))

    def test_concurrent_first_open_retains_all_assignments(self):
        with tempfile.TemporaryDirectory() as td:
            def create(i):
                ResearchStore(td).assign(str(i), {'slot': i})
            with ThreadPoolExecutor(max_workers=16) as pool:
                list(pool.map(create, range(32)))
            self.assertEqual(len(ResearchStore(td).all('assignments')), 32)

    def test_optional_missing_diagnostics_do_not_invent_a_number(self):
        with tempfile.TemporaryDirectory() as td:
            s = ResearchStore(td)
            s.assign('a', {'slot': 0, 'question_id': 'q'})
            row = dict(ok=True, auc=.5, bacc=.5, joint=.5, xdev_joint=.5, xdev_mean=.5, scale_gap=float('nan'))
            self.assertIsNone(s.complete('a', row)['scale_gap'])
            s.assign('b', {'slot': 0, 'question_id': 'q'})
            row['auc'] = float('nan')
            with self.assertRaises(ValueError):
                s.complete('b', row)

    def test_disabled_feedback_and_memory_have_no_score_leak(self):
        with tempfile.TemporaryDirectory() as td:
            s = ResearchStore(td)
            s.assign("a", {"slot": 0, "question_id": "q"})
            s.complete("a", {"outcome": "accepted", "joint": .991, "xdev_joint": .992})
            policy = self.spec()["policy"]
            policy.update(research=False, observations=False)
            self.assertNotIn("joint", json.dumps(s.memory(0, policy, "none")))
            policy["history"] = False
            self.assertNotIn("a", s.memory(0, policy, "aggregate"))

    def test_public_projection_cannot_read_other_runs_or_hidden_feedback(self):
        exp = {"spec": self.spec()}
        exp["spec"]["policy"].update(history=False, literature=False, visible_dev=False)
        with patch.object(session, "experiment", return_value=exp):
            for path in ("logs/frontier.json", "knowledge/literature/paper.md", "programs/old_candidate.py",
                         "data/feats/split_dev__dinov3_h16.npz", ".runtime/experiment.json", "harness/inner_loop.py"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    session.resolve_public(path)
            self.assertTrue(str(session.resolve_public("harness/torch_heads.py")).endswith(".public/harness/torch_heads.py"))
            self.assertFalse(session.permits_tool("read_knowledge"))

    def test_control_check_rejects_an_extra_unregistered_change(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td, "a.py"), Path(td, "b.py")
            a.write_text("class A:\n tier='T2'\n def score(self,x): return x\n def adapt_loss(self,x): return x\nPROGRAM=A\n")
            b.write_text("class B:\n tier='T2'\n def score(self,x): return x\n def adapt_loss(self,x): return x*2\nPROGRAM=B\n")
            self.assertTrue(controlled_change(a, b, "adapt_loss"))
            b.write_text(b.read_text().replace("tier='T2'", "tier='T1'"))
            self.assertFalse(controlled_change(a, b, "adapt_loss"))


if __name__ == "__main__":
    unittest.main()
