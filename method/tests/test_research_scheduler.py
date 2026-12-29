from concurrent.futures import Future
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harness import session
from harness.research import ResearchStore, CARD_FIELDS
from proposer import tools
import research_harness as controller

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


class SchedulerTests(unittest.TestCase):
    def test_dependent_streams_restart_without_reproposal_or_duplicate_commit(self):
        self.run_scheduler('local_v2')

    def test_global_streams_resume_with_control_and_publication_memory(self):
        self.run_scheduler('global_local')

    def run_scheduler(self, strategy):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for folder in ('.runtime', 'logs', 'programs'):
                (root/folder).mkdir()
            spec = json.loads((HERE/'fixtures/spec_research_v2.json').read_text())
            spec.update(slots=['T0','T0'], run_name='fixture')
            spec['policy'].update(literature=False, sources=False)
            spec['research']['strategy'] = strategy
            spec['budget'].update(rounds=2, parallel=2, queue_limit=2)
            identity = {'spec': spec, 'experiment_id': 'fixture', 'release': {'digest': 'fixture'}}
            (root/'.runtime/experiment.json').write_text(json.dumps(identity))
            (root/'.runtime/evaluator.json').write_text('{"xdev_dir":"/fixture/evaluation"}')
            store = ResearchStore(root)
            proposed, scored = [], []
            interrupt = [True]

            class Pool:
                def __init__(self, *args, **kwargs):
                    pass
                def close(self):
                    pass
                def submit(self, job):
                    scored.append((job['name'], job['preflight_only']))
                    f = Future()
                    if job['preflight_only']:
                        f.set_result({'ok': True, 'preflight': {'fit_score': 'passed'}, 'wall': .1})
                    else:
                        f.set_result({'ok': True, 'record': {'ok': True, 'name': job['name']}, 'wall': .1})
                    return f

            class Model:
                def __init__(self, **kwargs):
                    self.client = SimpleNamespace(models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id='Qwen3.8-27B')])))
                def run(self, **kwargs):
                    name = session.CURRENT.get()
                    a = store.get('assignments', name)
                    if a['parent']:
                        assert store.get('results', a['parent']) is not None
                        assert a['parent'] in json.dumps(a['memory'])
                    proposed.append(name)
                    card = {k: 'fixture' for k in CARD_FIELDS}
                    card.update(parent_candidate=a['parent'], control_candidate=a.get('control', ''), knowledge_ids=[],
                                change_target='fit', source_basis='experiment')
                    store.card(name, card)
                    (root/'programs'/f'{name}.py').write_text(
                        f'class Candidate:\n    def fit(self, x):\n        return x * {a["iteration"]}\nPROGRAM = Candidate\n')
                    Path(kwargs['transcript_path']).write_text('{"kind":"fixture"}\n')
                    return SimpleNamespace(written=[name], final_text='fixture', stats=SimpleNamespace(to_dict=lambda: {'completion_tokens': 10}))

            def row(iteration, cand, record, best):
                return {'system': cand['name'], 'iteration': iteration, 'outcome': 'accepted', 'ok': True,
                        'auc': .8, 'joint': .8, 'bacc': .8, 'xdev_joint': .8, 'xdev_mean': .8,
                        'fingerprint': cand['name']}

            original_complete = ResearchStore.complete
            def complete(instance, name, result):
                value = original_complete(instance, name, result)
                if interrupt[0] and name == 'cand_i3001_s1_0':
                    interrupt[0] = False
                    controller.STOP.set()
                return value

            patches = [patch.object(controller, 'ScoringPool', Pool), patch.object(controller, 'QwenProposer', Model),
                       patch.object(controller, 'verify_workspace'), patch.object(controller, 'prompt', return_value='fixture'),
                       patch.object(session, 'ROOT', root), patch.object(session, 'experiment', return_value=identity),
                       patch.object(tools, 'ROOT', td), patch('meta_harness.score_row', side_effect=row),
                       patch('harness.inner_loop.RunRecord.from_dict', side_effect=lambda r: SimpleNamespace(**r)),
                       patch.object(ResearchStore, 'complete', complete),
                       patch.dict('os.environ', {e['api_key_env']: 'fixture' for e in spec['proposers']})]
            from contextlib import ExitStack
            controller.STOP.clear()
            with ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                controller.run(root, [0,1])
                self.assertTrue((root/'logs/interrupted.json').exists())
                controller.STOP.clear()
                controller.run(root, [0,1])
                controller.run(root, [0,1])
            lines = [json.loads(l) for l in (root/'logs/evolution_summary.jsonl').read_text().splitlines()]
            self.assertEqual(len(lines), 5)
            self.assertEqual(len({r['system'] for r in lines}), 5)
            self.assertEqual(len(proposed), 4)
            self.assertEqual(len(scored), 9)
            self.assertEqual(len(store.all('results')), 5)
            budget = json.loads((root/'logs/completed.json').read_text())
            self.assertEqual(budget['completed'], 4)
            self.assertFalse(budget['budget_limited'])


if __name__ == '__main__':
    unittest.main()
