import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch

from harness.inner_loop import align_reference, support_digest, run_candidate, Workspace
from harness.t2 import AdaptBatch, preflight_adapt_loss
from programs.detector_program import DetectorProgram, FeatureBundle
from harness import source_library


def bundle(n=80):
    b = FeatureBundle(np.arange(n*4, dtype=np.float32).reshape(n, 4), np.arange(n) % 2,
                      np.array([str(i//8) for i in range(n)]), np.full(n, "g"),
                      np.full(n, "JPEG"), np.full(n, 512), np.full(n, 512))
    b.row_ids = np.arange(n)
    return b


class Stable(DetectorProgram):
    def fit(self, train):
        pass
    def score(self, data):
        return data.F[:, 0].astype(float)


class FullTierTests(unittest.TestCase):
    def test_common_cohort_reorders_and_rejects_missing_or_changed_rows(self):
        full = bundle()
        subset = full.subset(np.array([7, 2, 11]))
        ref = {"row_ids": {"dev": subset.row_ids.tolist()}, "support": {"dev": support_digest(subset)}}
        got = align_reference(full, "dev", ref)
        np.testing.assert_array_equal(got.row_ids, subset.row_ids)
        np.testing.assert_array_equal(got.F, subset.F)
        with self.assertRaisesRegex(ValueError, "lost reference"):
            align_reference(full.subset(np.arange(7)), "dev", ref)
        full.y[7] = 0
        with self.assertRaisesRegex(ValueError, "labels or groups"):
            align_reference(full, "dev", ref)

    def test_common_support_failure_prevents_any_metrics(self):
        b = bundle()
        ws = Workspace("fixture", b, {"native": b})
        ws._cache[("raw",)] = (b, ws.dev)
        with tempfile.TemporaryDirectory() as td:
            Path(td, "reference.json").write_text(json.dumps({"row_ids": {"dev:native": [999]}, "support": {"dev:native": "bad"}}))
            with patch("harness.features.load_backbone"), patch("harness.feature_cache.adapter_identity", return_value="frozen"), patch.object(ws, "reextract_dev", return_value=ws.dev), patch("harness.inner_loop.evaluate") as evaluate:
                rec = run_candidate("fixture", Stable, ws, common_eval=True, reference_dir=td)
            self.assertFalse(rec.ok)
            self.assertIn("SUPPORT MISMATCH", rec.error)
            evaluate.assert_not_called()

    def test_all_tiers_use_identical_cohort_and_collection_gate(self):
        from harness.inner_loop import DEV_VARIANTS
        b = bundle(2080)
        cohort = b.subset(np.arange(40, 2040))
        keys = ["dev:" + v for v in DEV_VARIANTS] + ["xdev:" + str(i) for i in range(5)]
        ref = {"row_ids": {k: cohort.row_ids.tolist() for k in keys},
               "support": {k: support_digest(cohort) for k in keys},
               "cross_source": {str(i): {"n": 2000, "auc": .5, "bacc": .5} for i in range(5)}}
        with tempfile.TemporaryDirectory() as td:
            Path(td, "reference.json").write_text(json.dumps(ref))
            for tier in ("T0", "T1", "T2"):
                cls = type("Candidate", (Stable,), {"tier": tier, "lora_plan": {}})
                ws = Workspace("fixture", b, {"native": b})
                ws._cache[("raw",)] = (b, ws.dev)
                with self.subTest(tier=tier), ExitStack() as stack:
                    stack.enter_context(patch("harness.features.load_backbone"))
                    stack.enter_context(patch("harness.feature_cache.adapter_identity", return_value="frozen"))
                    stack.enter_context(patch("harness.t1.build_t1_train", return_value=(b, 0)))
                    stack.enter_context(patch("harness.adapter_cache.adapt", return_value=(SimpleNamespace(), None, None, 0)))
                    stack.enter_context(patch("harness.t2.extract_with", return_value=b))
                    stack.enter_context(patch.object(ws, "reextract_dev", side_effect=lambda *a, variants: {v: bundle(2080) for v in variants}))
                    stack.enter_context(patch.object(ws, "reextract_xdev", return_value={str(i): bundle(2080) for i in range(5)}))
                    result = SimpleNamespace(cost={}, cross_source={str(i): {"n": 2000, "auc": .6, "bacc": .6} for i in range(5)})
                    evaluate = stack.enter_context(patch("harness.inner_loop.evaluate", return_value=result))
                    rec = run_candidate("fixture", cls, ws, common_eval=True, reference_dir=td)
                    self.assertTrue(rec.ok, rec.error)
                    self.assertTrue(rec.verdict.accept)
                    for v in evaluate.call_args.args[1].values():
                        np.testing.assert_array_equal(v.row_ids, cohort.row_ids)
                    for v in evaluate.call_args.kwargs["cross_source"].values():
                        np.testing.assert_array_equal(v.row_ids, cohort.row_ids)

    def test_loss_preflight_catches_fixed_batch_and_preserves_rng(self):
        batch = AdaptBatch(torch.randn(32, 4), None, torch.zeros(32, 3, 2, 2),
                           torch.zeros(32), np.full(32, "g"), np.full(32, -1))
        head = torch.nn.Linear(4, 1)
        class Good:
            calls = 0
            def adapt_loss(self, b, h):
                self.calls += 1
                return h(b.pooled).square().mean() + torch.rand(())
        class Bad:
            def adapt_loss(self, b, h):
                return (h(b.pooled).flatten() + torch.ones(32)).reshape(len(b.y)).sum()
        good = Good()
        state = torch.random.get_rng_state().clone()
        preflight_adapt_loss(good, batch, head)
        self.assertEqual(good.calls, 0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        with self.assertRaisesRegex(ValueError, "preflight failed at batch size"):
            preflight_adapt_loss(Bad(), batch, head)

    def test_source_access_blocks_symlinks_escape_and_binary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td, "paper")
            root.mkdir()
            Path(root, "model.py").write_text("pass\n")
            Path(root, "weights.pt").write_bytes(b"weights")
            Path(root, "escape.py").symlink_to(Path(td, "outside.py"))
            Path(td, "outside.py").write_text("private\n")
            with patch.object(source_library, "repositories", return_value={"paper": root}):
                self.assertEqual(source_library.files("paper"), ["model.py"])
                self.assertIn("pass", source_library.read("paper", "model.py"))
                for path in ("../outside.py", "escape.py", "weights.pt", "/etc/passwd"):
                    with self.assertRaises(ValueError):
                        source_library.read("paper", path)

    def test_full_reads_are_credited_and_family_pages_are_disjoint(self):
        from proposer.tools import read_knowledge
        from harness.knowledge import load_all, family_detail
        entry = load_all()[0]
        with patch("harness.knowledge.record_retrieval") as record:
            self.assertIn(entry.id, read_knowledge(entry.id))
            record.assert_called_once()
        a = family_detail("paired-alignment", offset=0)
        b = family_detail("paired-alignment", offset=24)
        self.assertNotEqual(a, b)
        self.assertLess(len(a), 8000)

    def test_failure_digest_reports_terminal_exception(self):
        from meta_harness import _fail_reason
        self.assertIn("size mismatch", _fail_reason({"error": "Traceback (most recent call last):\n frame\nValueError: size mismatch"}))


if __name__ == "__main__":
    unittest.main()
