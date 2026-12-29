import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from openai import APITimeoutError

from harness import session
from harness.research import CARD_FIELDS, ResearchStore, controlled_change
from proposer import tools
from proposer.qwen_proposer import QwenProposer, compact_context, context_chars, final_delivery_messages
from research_harness import DeliveryChecks
from tests.test_research_delivery import response


def card(parent='', control=''):
    value = {key: 'fixture' for key in CARD_FIELDS}
    value.update(parent_candidate=parent, control_candidate=control, knowledge_ids=[])
    return value


class RecoveryTests(unittest.TestCase):
    def test_final_projection_retains_evidence_without_tool_history(self):
        messages = [{'role': 'system', 'content': 'fixed contract'},
                    {'role': 'user', 'content': 'assigned task'},
                    {'role': 'assistant', 'tool_calls': [{'id': 'a', 'function': {
                        'name': 'read_file', 'arguments': '{"path":"api.py"}'}}]},
                    {'role': 'tool', 'tool_call_id': 'a', 'content': 'PIL input and output'},
                    {'role': 'assistant', 'content': 'WRITE_PROGRAM candidate\n```python\nPROGRAM=broken\n```'},
                    {'role': 'user', 'content': '[harness] failed: wrong image type'}]
        projected = final_delivery_messages(messages, card(), 'candidate', 10000)
        self.assertEqual(projected[:2], messages[:2])
        self.assertTrue(all(m['role'] != 'tool' and 'tool_calls' not in m for m in projected))
        joined = json.dumps(projected)
        for expected in ('PIL input and output', 'wrong image type', 'PROGRAM=broken',
                         'WRITE_PROGRAM candidate', 'control_candidate'):
            self.assertIn(expected, joined)

    def test_image_operation_checks_real_pil_contract(self):
        import numpy as np
        from PIL import Image
        from harness.preflight import candidate_preflight
        from programs.baseline_linear_probe import LinearProbe
        from programs.detector_program import FeatureBundle
        bundle = FeatureBundle(np.random.default_rng(0).normal(size=(64,8)).astype('float32'),
            np.arange(64)%2, np.full(64,'g'), np.full(64,'g'), np.full(64,'JPEG'),
            np.full(64,512), np.full(64,512))
        workspace = SimpleNamespace(backbone='fixture', bundles_for=lambda views: (bundle, {}))
        spec = {'slots':['T1'], 'dataset':{'views':['raw']}, 'seed':0,
                'capabilities':{'image_op':True, 'synth':True, 'head':True}}
        class Good(LinearProbe):
            tier = 'T1'
            def train_image_op(self, im, rng):
                return im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if rng.random() < .5 else im
        class ArrayInput(Good):
            def train_image_op(self, im, rng):
                return im.reshape(im.shape)
        class ArrayOutput(Good):
            def train_image_op(self, im, rng):
                return np.asarray(im)
        self.assertIn('image_op', candidate_preflight(Good, workspace, spec))
        for cls, error in ((ArrayInput, 'receives a PIL.Image'), (ArrayOutput, 'must return PIL.Image')):
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(ValueError, error):
                candidate_preflight(cls, workspace, spec)

    def test_prototype_has_a_synthetic_user_without_host_passwd(self):
        from proposer.sandbox import run_python
        result = run_python("import getpass; assert getpass.getuser() == 'rsi-prototype'")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_preflight_uses_the_formal_batch_tolerance(self):
        import numpy as np
        from harness.preflight import candidate_preflight
        from programs.baseline_linear_probe import LinearProbe
        from programs.detector_program import FeatureBundle
        n = 64
        bundle = FeatureBundle(np.random.default_rng(0).normal(size=(n,8)).astype('float32'),
            np.arange(n)%2, np.full(n,'g'), np.full(n,'g'), np.full(n,'JPEG'), np.full(n,512), np.full(n,512))
        workspace = SimpleNamespace(backbone='fixture', bundles_for=lambda views: (bundle, {}))
        spec = {'slots':['T0'], 'dataset':{'views':['raw']}, 'seed':0,
                'capabilities':{'image_op':True, 'synth':True, 'head':True}}
        with patch('harness.preflight.batch_invariance_shift', return_value=5e-7):
            self.assertEqual(candidate_preflight(LinearProbe, workspace, spec)['fit_score'], 'passed')
        with patch('harness.preflight.batch_invariance_shift', return_value=1e-3):
            with self.assertRaisesRegex(ValueError, 'BATCH DEPENDENCE'):
                candidate_preflight(LinearProbe, workspace, spec)

    def test_failed_parent_is_evidence_but_not_an_executable_control(self):
        with tempfile.TemporaryDirectory() as td:
            store = ResearchStore(td)
            store.assign('parent', {'slot': 1, 'parent': '', 'question_id': 'q'})
            store.complete('parent', {'outcome': 'failed', 'error': 'no code delivered'})
            store.assign('child', {'slot': 1, 'parent': 'parent', 'question_id': 'q'})
            with self.assertRaisesRegex(ValueError, 'existing source'):
                store.card('child', card('parent', 'parent'))
            store.card('child', card('parent', ''))
            self.assertEqual(store.get('cards', 'child')['parent_candidate'], 'parent')
            self.assertFalse(controlled_change(Path(td)/'missing.py', Path(td)/'child.py', 'fit'))

    def test_revision_checks_are_repeated_cached_and_charged(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'programs').mkdir()
            path = root/'programs/candidate.py'
            calls = []
            def check(spent):
                calls.append(spent)
                return {'ok': len(calls) > 1, 'wall': 3, 'error': '/mnt/private/file.py: shape',
                        'preflight': {'fit_score': 'passed'}}
            validator = DeliveryChecks(root, 'candidate', check, 120)
            path.write_text('broken')
            self.assertFalse(validator(['candidate'])[0])
            self.assertNotIn('/mnt/private', validator(['candidate'])[1])
            path.write_text('fixed')
            self.assertTrue(validator(['candidate'])[0])
            self.assertTrue(validator(['candidate'])[0])
            self.assertEqual(calls, [0, 3])
            self.assertEqual(validator.report()['wall'], 6)
            self.assertEqual(len(list((root/'logs/delivery_sources/candidate').glob('*.py'))), 2)

    def test_no_unchecked_revision_after_repair_cap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'programs').mkdir()
            validator = DeliveryChecks(root, 'candidate', lambda spent: {'ok': False, 'wall': 1}, 120)
            for i in range(4):
                (root/'programs/candidate.py').write_text(str(i))
                self.assertFalse(validator(['candidate'])[0])
            self.assertEqual(len(validator.report()['revisions']), 3)
            self.assertIsNone(validator.report()['latest'])

    def test_context_compaction_preserves_constraints_code_and_tool_pairs(self):
        messages = [{'role': 'system', 'content': 'fixed contract'}, {'role': 'user', 'content': 'assigned task'}]
        for i in range(12):
            messages += [{'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': str(i), 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"path":"api.py"}'}}]},
                {'role': 'tool', 'tool_call_id': str(i), 'content': 'source' * 5000}]
        program = {'role': 'assistant', 'content': 'WRITE_PROGRAM candidate\n```python\nPROGRAM = object\n```'}
        messages += [program, {'role': 'user', 'content': 'repair the device error'},
                     {'role': 'assistant', 'content': 'understood'}]
        freed, fits = compact_context(messages, [], 8000)
        self.assertTrue(fits)
        self.assertGreater(freed, 250000)
        self.assertLess(context_chars(messages, []), 16000)
        self.assertEqual(messages[0]['content'], 'fixed contract')
        self.assertIn(program, messages)
        for i, message in enumerate(messages):
            if message['role'] == 'tool':
                self.assertEqual(messages[i-1]['tool_calls'][0]['id'], message['tool_call_id'])

    def run_session(self, replies, check=None, budget=30000):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = ResearchStore(root)
            store.assign('candidate', {'slot': 0, 'question_id': 'q', 'parent': ''})
            store.card('candidate', card())
            requests = []
            def create(**kwargs):
                requests.append(kwargs)
                item = next(replies)
                if isinstance(item, Exception):
                    raise item
                return item
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            spec = {'policy': {'literature': False, 'sources': False, 'history': False}}
            with patch.object(session, 'ROOT', root), patch.object(tools, 'ROOT', td), \
                 patch.object(session, 'experiment', return_value={'spec': spec}), \
                 patch('proposer.qwen_proposer.OpenAI', return_value=client), \
                 patch.dict('proposer.qwen_proposer.CONTENT_WRITERS', {'WRITE_PROGRAM': lambda *args: 'WROTE candidate; imports cleanly'}):
                tools.set_session_tag('candidate')
                result = QwenProposer().run('system', 'task', str(root/'trace.jsonl'), max_turns=8,
                                            completion_budget=budget, delivery_check=check)
            trace = [json.loads(line) for line in (root/'trace.jsonl').read_text().splitlines()]
            return result, requests, trace

    def test_repaired_program_is_rechecked_before_success(self):
        checks = iter([(False, 'device mismatch'), (True, 'passed')])
        replies = iter([response('WRITE_PROGRAM candidate\n```python\nPROGRAM=broken\n```'),
                        response('WRITE_PROGRAM candidate\n```python\nPROGRAM=fixed\n```')])
        result, _, trace = self.run_session(replies, lambda written: next(checks))
        self.assertTrue(result.ok)
        self.assertEqual(result.stats.delivery_checks, 2)
        self.assertEqual(result.stats.delivery_failures, 1)
        self.assertEqual([e['ok'] for e in trace if e['kind']=='delivery_check'], [False, True])

    def test_timeout_is_recovered_once_and_unknown_tokens_are_charged(self):
        error = APITimeoutError(request=httpx.Request('POST', 'http://fixture/v1'))
        replies = iter([error, response('WRITE_PROGRAM candidate\n```python\nPROGRAM=object\n```')])
        result, requests, _ = self.run_session(replies)
        self.assertTrue(result.ok)
        self.assertEqual(result.stats.api_retries, 1)
        self.assertEqual(result.stats.unknown_completion_tokens, requests[0]['max_tokens'])
        self.assertEqual(result.stats.completion_tokens, requests[0]['max_tokens'] + 12)
        self.assertFalse(requests[1]['extra_body']['chat_template_kwargs']['enable_thinking'])
        # Bounded by the in-experiment cap, which is 12,288 now: the old
        # 6,144 was below both reasoning phases' ceilings and was the
        # real budget for every turn, truncating `analyse` 73% of the
        # time. What this asserts is that the retry is still capped
        # below the rescue phase's own 24,576, not the value itself.
        self.assertLessEqual(requests[1]['max_tokens'], 12288)
        self.assertNotIn('tools', requests[1])

    def test_timeouts_cannot_run_past_the_token_budget(self):
        error = APITimeoutError(request=httpx.Request('POST', 'http://fixture/v1'))
        result, requests, _ = self.run_session(iter([error]), budget=1000)
        self.assertEqual(len(requests), 1)
        self.assertEqual(result.stats.completion_tokens, 1000)
        self.assertIn('APITimeoutError', result.stats.stop_reason)
        self.assertEqual(result.stats.api_retries, 0)


if __name__ == '__main__':
    unittest.main()
