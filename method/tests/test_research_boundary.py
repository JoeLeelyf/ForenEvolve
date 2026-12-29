import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from harness import session, knowledge
from harness.research import ResearchStore
from proposer import tools, sandbox


class BoundaryTests(unittest.TestCase):
    def test_real_sandbox_and_file_tools_respect_each_ablation(self):
        if not shutil.which('bwrap'):
            self.fail('release verification requires bubblewrap')
        for disabled in ('literature', 'sources', 'history', 'visible_dev'):
            with self.subTest(disabled=disabled), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                policy = dict(literature=True, sources=True, history=True, observations=True, research=True, visible_dev=True)
                policy[disabled] = False
                if disabled == 'literature':
                    policy['sources'] = False
                exp = {'spec': {'policy': policy}}
                for folder in ('programs', '.public/harness', 'data/feats', 'knowledge/literature', 'logs', '.scratch/paper_sources'):
                    (root/folder).mkdir(parents=True, exist_ok=True)
                for name in ('programs/__init__.py', 'programs/detector_program.py', '.public/harness/__init__.py', '.public/harness/torch_heads.py'):
                    (root/name).write_text('PUBLIC_API = True\n')
                (root/'programs/old.py').write_text('OLD = 1\n')
                (root/'knowledge/literature/paper.md').write_text('LITERATURE_MARKER\n')
                (root/'data/feats/split_train__fixture.npz').write_bytes(b'train')
                (root/'data/feats/split_dev__fixture.npz').write_bytes(b'dev')
                (root/'logs/frontier.json').write_text('{"secret_score":0.99}')
                store = ResearchStore(root)
                store.assign('old', {'slot': 0, 'question_id': 'q'})
                store.complete('old', {'outcome': 'accepted'})
                with patch.object(session, 'ROOT', root), patch.object(session, 'experiment', return_value=exp), \
                     patch.object(tools, 'ROOT', td), patch.object(sandbox, 'ROOT', root):
                    tools.set_session_tag('current')
                    self.assertIn('PUBLIC_API', tools.grep('PUBLIC_API', 'harness'))
                    with self.assertRaises(tools.ToolError):
                        tools.read_file('logs/frontier.json')
                    if not policy['literature']:
                        with self.assertRaises(tools.ToolError):
                            tools.read_file('knowledge/literature/paper.md')
                    if not policy['sources']:
                        self.assertTrue(tools.dispatch('list_source_repos', '{}').startswith('REFUSED:'))
                    code = f'''from pathlib import Path
import os
r=Path({td!r})
assert not (r/'logs/frontier.json').exists()
assert not (r/'.runtime/research.sqlite').exists()
assert not (r/'.scratch/paper_sources').exists()
assert (r/'data/feats/split_train__fixture.npz').exists()
assert (r/'programs/old.py').exists() == {policy['history']!r}
assert (r/'knowledge/literature/paper.md').exists() == {policy['literature']!r}
assert (r/'data/feats/split_dev__fixture.npz').exists() == {policy['visible_dev']!r}
assert not os.environ.get('RSI_REMOTE_KEY_0')
print('projection_passed')
'''
                    result = sandbox.run_python(code)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('projection_passed', result.stdout)

    def test_family_page_does_not_return_pilot_results(self):
        with patch.object(session, 'experiment', return_value={'spec': {'policy': {}}}), \
             patch('harness.families.capabilities', return_value={'pooled_features': True}), \
             patch.object(knowledge, 'load_all', return_value=[]):
            result = knowledge.family_detail('frozen-vfm-probe')
        self.assertNotIn('0.9488', result)
        self.assertNotIn('What we have found here', result)


if __name__ == '__main__':
    unittest.main()
