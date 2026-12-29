import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor
from unittest.mock import patch

from harness import source_library as lib
from proposer.qwen_proposer import PHASES, choose_phase


class SourceRegistryTests(unittest.TestCase):
    def test_generic_file_tool_cannot_bypass_paper_source_verification(self):
        from proposer.tools import _resolve, ToolError
        with self.assertRaises(ToolError):
            _resolve(str(lib.CHECKOUTS / "DINO-Detect/README.md"))

    def test_only_verified_pinned_unmodified_sources_are_readable(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "Paper"
            (root / ".git").mkdir(parents=True)
            (root / ".git/HEAD").write_text("a" * 40 + "\n")
            code = root / "model.py"
            code.write_text("pass\n")
            row = {"name": "Paper", "status": "verified", "commit": "a" * 40,
                   "file_sha256": {"model.py": hashlib.sha256(code.read_bytes()).hexdigest()}}
            registry = base / "registry.json"
            registry.write_text(json.dumps({"repositories": [row]}))
            with patch.object(lib, "REGISTRY", registry), patch.object(lib, "CHECKOUTS", base):
                self.assertIn("Paper", lib.repositories())
                self.assertIn("pass", lib.read("Paper", "model.py"))
                code.write_text("changed\n")
                with self.assertRaisesRegex(ValueError, "pinned registry"):
                    lib.read("Paper", "model.py")
                (root / ".git/HEAD").write_text("b" * 40)
                self.assertNotIn("Paper", lib.repositories())
                (root / ".git/HEAD").write_text("a" * 40)
                row["status"] = "identity_unverified"
                registry.write_text(json.dumps({"repositories": [row]}))
                self.assertNotIn("Paper", lib.repositories())

    def test_symlinked_git_head_cannot_activate_repository(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "Paper"
            (root / ".git").mkdir(parents=True)
            (base / "head").write_text("a" * 40)
            (root / ".git/HEAD").symlink_to(base / "head")
            with patch.object(lib, "CHECKOUTS", base), patch.object(lib, "registry", return_value={
                "repositories": [{"name": "Paper", "status": "verified", "commit": "a" * 40}]
            }):
                self.assertNotIn("Paper", lib.repositories())

    def test_all_source_and_family_retrievals_use_browse_budget(self):
        for name in ("open_family", "list_source_repos", "list_source_files", "read_source"):
            self.assertIs(choose_phase(name, False), PHASES["browse"])
            self.assertIs(choose_phase(name, True), PHASES["synthesise"])

    def test_next_round_can_start_before_slowest_session_with_global_limit(self):
        from meta_harness import propose_iteration
        from proposer.qwen_proposer import ProposerResult, SessionStats
        slow_started, next_started = threading.Event(), threading.Event()
        release_slow = threading.Event()
        active = peak = 0
        lock = threading.Lock()

        def session(round_id, slot):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if round_id == 1 and slot == 0:
                    slow_started.set()
                    if not release_slow.wait(5):
                        raise RuntimeError("slow fixture was not released")
                if round_id == 2:
                    next_started.set()
                return slot, ProposerResult(ok=True, stats=SessionStats(), written=[])
            finally:
                with lock:
                    active -= 1

        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "sessions").mkdir()
            with ThreadPoolExecutor(max_workers=2) as sessions, ThreadPoolExecutor(max_workers=2) as batches:
                first = batches.submit(propose_iteration, 1, [("A", ""), ("B", "")], 2,
                                       lambda slot: session(1, slot), str(Path(temp, "summary.jsonl")), None, sessions)
                try:
                    self.assertTrue(slow_started.wait(3))
                    second = batches.submit(propose_iteration, 2, [("A", ""), ("B", "")], 2,
                                            lambda slot: session(2, slot), str(Path(temp, "summary.jsonl")), None, sessions)
                    self.assertTrue(next_started.wait(3))
                    self.assertFalse(first.done())
                    self.assertLessEqual(peak, 2)
                finally:
                    release_slow.set()
                first.result()
                second.result()

    def test_cancelled_session_keeps_round_resumable(self):
        from meta_harness import propose_iteration
        def cancelled(slot):
            raise CancelledError()
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "sessions").mkdir()
            with self.assertRaises(CancelledError):
                propose_iteration(1, [("A", "")], 1, cancelled, str(Path(temp, "summary.jsonl")))
            self.assertFalse(Path(temp, "proposal_1.json").exists())


if __name__ == "__main__":
    unittest.main()
