import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from harness.evaluate import balanced_accuracy, fit_threshold, score_array
from harness.experiment import digest, validate
from harness.inner_loop import Workspace
from harness.knowledge import Entry, search
from harness.preflight import candidate_preflight
from harness import source_library as sources
from programs.baseline_linear_probe import LinearProbe
from programs.detector_program import FeatureBundle
from proposer import tools
from tests import test_delivery_recovery as recovery
from tests.test_research_delivery import response


def fixture():
    n = 64
    b = FeatureBundle(np.random.default_rng(0).normal(size=(n, 8)).astype('float32'),
                     np.arange(n) % 2, np.full(n, 'g'), np.full(n, 'g'),
                     np.full(n, 'JPEG'), np.full(n, 512), np.full(n, 512))
    ws = SimpleNamespace(backbone='fixture', bundles_for=lambda views: (b, {}))
    spec = dict(slots=['T2'], seed=0, dataset=dict(views=['raw'], train_rows=n),
                capabilities=dict(image_op=True, synth=True, head=True))
    return ws, spec


class RefineTests(unittest.TestCase):
    def test_tensor_and_numpy_use_identical_threshold_contract(self):
        y = np.array([0, 0, 1, 1])
        s = torch.tensor([-2., -1., 1., 2.])
        self.assertEqual(fit_threshold(y, s), fit_threshold(y, s.numpy()))
        self.assertEqual(balanced_accuracy(y, s, 0), 1.)
        for bad in (np.zeros((4, 1)), [0., 1., np.nan, 2.]):
            with self.assertRaises(ValueError):
                score_array(bad, 4)

    def test_failure_feedback_keeps_sanitized_function_location(self):
        from meta_harness import score_row
        record = SimpleNamespace(ok=False, tier='T2', fingerprint='', wall_seconds=1,
            error='Traceback:\n  File "/mnt/private/evaluate.py", line 145, in balanced_accuracy\nRuntimeError: Bool')
        row = score_row(1, {'name': 'fixture'}, record, 0)
        self.assertEqual(row['failure_frames'], [dict(module='evaluate.py', line=145, function='balanced_accuracy')])
        self.assertNotIn('/mnt/private', json.dumps(row))

    def test_excluded_collection_changes_identity_and_validates(self):
        spec = json.loads((Path(__file__).parent / 'fixtures/spec_research_v2_3.json').read_text())
        validate(spec)
        old = copy.deepcopy(spec)
        del old['evaluation']
        self.assertNotEqual(digest(spec), digest(old))
        for names in (['Excluded', 'Excluded'], ['../escape'], ['L3-Excluded']):
            spec['evaluation']['excluded_collections'] = names
            with self.assertRaises(ValueError):
                validate(spec)

    def test_exclusion_applies_before_cached_bundle_read(self):
        b = fixture()[0].bundles_for(('raw',))[0]
        ws = Workspace('fixture', b, excluded_collections=('Excluded',),
                       _xdev_paths={'L3-Excluded': {'raw': 'forbidden'}, 'L3-Keep': {'raw': 'allowed'}})
        with patch.object(FeatureBundle, 'from_views', return_value=b) as read:
            self.assertEqual(set(ws.xdev_for(('raw',))), {'L3-Keep'})
            self.assertNotIn('forbidden', str(read.call_args_list))

    def test_exclusion_applies_before_pixel_extraction(self):
        b = fixture()[0].bundles_for(('raw',))[0]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'fixture.parquet'
            path.touch()
            ws = Workspace('fixture', b, excluded_collections=('Excluded',), _xdev_manifest=str(path))
            man = pd.DataFrame({'l3_benchmark': ['Excluded', 'Keep']})
            with patch('pandas.read_parquet', return_value=man), patch('harness.t2.extract_with', return_value=b) as extract:
                self.assertEqual(set(ws.reextract_xdev(None, ('raw',), 'cpu')), {'L3-Keep'})
                self.assertEqual(extract.call_count, 1)
                self.assertEqual(extract.call_args.args[1]['l3_benchmark'].tolist(), ['Keep'])

    def test_repeated_keywords_cannot_dominate_exact_method(self):
        spam = Entry('unrelated', 'literature', 'Unrelated', body='loss ' * 10000)
        exact = Entry('geometry-loss', 'literature', 'Geometry loss', depends_on='paired features')
        with patch('harness.knowledge.load_all', return_value=[spam, exact]):
            self.assertEqual(search('geometry loss')[0].id, exact.id)
        self.assertIn('paired features', exact.summary())
        exact.changes = 'very long recipe ' * 1000
        self.assertIn('paired features', exact.summary(field_limit=320))

    def test_legacy_name_cannot_bypass_pin_and_empty_reads_fail(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'DRCT-main'
            (root / '.git').mkdir(parents=True)
            (root / '.git/HEAD').write_text('a' * 40)
            path = root / 'model.py'
            path.write_text('pass\n')
            row = dict(name='DRCT-main', status='verified', commit='a' * 40,
                       file_sha256={'model.py': hashlib.sha256(path.read_bytes()).hexdigest()})
            with patch.object(sources, 'CHECKOUTS', Path(td)), patch.object(sources, 'registry', return_value={'repositories': [row]}):
                with self.assertRaisesRegex(ValueError, 'empty'):
                    sources.read('DRCT-main', 'model.py', 999)
                path.write_text('changed\n')
                with self.assertRaisesRegex(ValueError, 'pinned'):
                    sources.read('DRCT-main', 'model.py')

    def test_missing_export_is_not_a_successful_write(self):
        with tempfile.TemporaryDirectory() as td, patch.object(tools, 'ROOT', td), \
             patch.object(tools, '_resolve', return_value=str(Path(td) / 'candidate.py')), \
             patch('proposer.sandbox.run_python', return_value=subprocess.CompletedProcess([], 0, 'None\n', '')):
            token = tools._CURRENT_CANDIDATE_TAG.set('candidate')
            try:
                self.assertTrue(tools.write_program('candidate', 'class Candidate: pass').startswith('ERROR:'))
            finally:
                tools._CURRENT_CANDIDATE_TAG.reset(token)

    def test_truncated_analysis_gets_bounded_tools_and_visible_conclusion(self):
        case = recovery.RecoveryTests()
        replies = iter([response('', finish='length'), response('The state must detach between batches.'),
                        response('WRITE_PROGRAM candidate\n```python\nPROGRAM=object\n```')])
        result, requests, trace = case.run_session(replies)
        self.assertTrue(result.ok)
        self.assertIn('tools', requests[1])
        self.assertFalse(requests[1]['extra_body']['chat_template_kwargs']['enable_thinking'])
        self.assertTrue(any(e['kind'] == 'analysis_conclusion' for e in trace))
        self.assertNotIn('tools', requests[2])

    def test_sequential_backward_rejects_persistent_live_graph(self):
        class Stateful(LinearProbe):
            tier = 'T2'
            lora_plan = dict(rows=64, r=1, alpha=2, epochs=1, batch_size=8, targets='attention-qv')
            def adapt_loss(self, batch, head):
                value = batch.pooled.mean(0)
                self.ema = value if not hasattr(self, 'ema') else .5 * self.ema + .5 * value
                return head(batch.pooled).square().mean() + self.ema.square().mean()
        ws, spec = fixture()
        with self.assertRaisesRegex(ValueError, 'sequential adapt_loss backward'):
            candidate_preflight(Stateful, ws, spec)

    def test_late_random_image_branch_is_exercised(self):
        class Branch(LinearProbe):
            tier = 'T1'
            def train_image_op(self, im, rng):
                if rng.random() < .5:
                    raise NameError('missing image dependency')
                return im
        ws, spec = fixture()
        spec['slots'] = ['T1']
        with self.assertRaisesRegex(ValueError, 'missing image dependency'):
            candidate_preflight(Branch, ws, spec)

    def test_operator_errors_preserve_the_failed_stage(self):
        from harness.t1 import OpCropSet
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'image.png'
            Image.new('RGB', (32, 32)).save(path)
            obj = OpCropSet.__new__(OpCropSet)
            obj.rows = pd.DataFrame([dict(path=str(path), label=0)])
            obj.crop, obj.seed, obj._synth = 16, 0, None
            def fail(im, rng):
                raise NameError('missing dependency')
            obj.image_op = fail
            with self.assertRaisesRegex(RuntimeError, 'train_image_op failed at training row 0'):
                obj[0]
            obj.rows.loc[0, 'path'] = str(Path(td) / 'unreadable')
            self.assertEqual(obj[0][-1], 0)


if __name__ == '__main__':
    unittest.main()
