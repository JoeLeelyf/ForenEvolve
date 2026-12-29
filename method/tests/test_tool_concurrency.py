import io
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from unittest.mock import patch

from proposer.tools import Tool, dispatch, run_python


class ToolConcurrencyTests(unittest.TestCase):
    def test_concurrent_tools_never_redirect_controller_stdout(self):
        entered = [Event(), Event()]
        release = Event()
        controller_stream = io.StringIO()

        def handler(slot):
            entered[slot].set()
            if not release.wait(3):
                raise RuntimeError("test timed out")
            return f"session {slot}"

        with patch("proposer.tools.TOOLS", {"fixture": Tool("fixture", handler, {})}), \
                patch.object(sys, "stdout", controller_stream), \
                ThreadPoolExecutor(max_workers=2) as pool:
            pending = [pool.submit(dispatch, "fixture", '{"slot": %d}' % i) for i in range(2)]
            try:
                self.assertTrue(all(e.wait(3) for e in entered))
                self.assertIs(sys.stdout, controller_stream)
                print("controller-only")
            finally:
                release.set()
            self.assertEqual([f.result() for f in pending], ["session 0", "session 1"])
            self.assertIs(sys.stdout, controller_stream)
        self.assertEqual(controller_stream.getvalue(), "controller-only\n")

    def test_prototype_failure_status_survives_output_truncation(self):
        result = subprocess.CompletedProcess([], 1, "looks fine " * 2000, "AssertionError")
        with patch("proposer.sandbox.run_python", return_value=result):
            actual = run_python("assert False")
        self.assertTrue(actual.startswith("[prototype returncode=1]"))
        self.assertIn("[truncated]", actual)

    def test_empty_success_is_distinguished_from_empty_failure(self):
        for code in (0, 1):
            with self.subTest(code=code), patch("proposer.sandbox.run_python",
                    return_value=subprocess.CompletedProcess([], code, "", "")):
                self.assertEqual(run_python("pass"), f"[prototype returncode={code}]\n(no output)")


if __name__ == "__main__":
    unittest.main()
