from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
import unittest

from programs.baseline_linear_probe import LinearProbe
from scripts.score_one import load_program_snapshot


class SnapshotTests(unittest.TestCase):
    def test_shared_baseline_snapshots_are_atomic_and_keep_class_identity(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            with ThreadPoolExecutor(max_workers=8) as pool:
                loaded = list(pool.map(lambda _: load_program_snapshot(root,'baseline_linear_probe',str(Path(td)/'states')), range(32)))
            self.assertTrue(all(cls is LinearProbe for cls in loaded))
            actual = Path(td,'program_snapshots/baseline_linear_probe.py').read_bytes()
            self.assertEqual(actual,(root/'programs/baseline_linear_probe.py').read_bytes())
            with self.assertRaisesRegex(ValueError,'changed'):
                load_program_snapshot(root,'baseline_linear_probe',str(Path(td)/'states'),'bad-sha')


if __name__=='__main__':
    unittest.main()
