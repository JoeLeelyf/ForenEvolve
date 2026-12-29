from pathlib import Path
import subprocess
import tempfile
import unittest
import venv


class RemoteSandboxTests(unittest.TestCase):
    def test_prototype_runs_from_symlinked_virtualenv(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = Path(td, "venv")
            venv.EnvBuilder(system_site_packages=True, symlinks=True).create(prefix)
            code = ("from proposer.sandbox import run_python; "
                    "r=run_python('import numpy; print(numpy.arange(4).sum())'); "
                    "print(r.stdout); print(r.stderr); raise SystemExit(r.returncode)")
            result = subprocess.run([str(prefix / "bin/python"), "-c", code],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("6", result.stdout)


if __name__ == "__main__":
    unittest.main()
