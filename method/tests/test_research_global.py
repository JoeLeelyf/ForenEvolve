import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harness import session
from harness.research import CARD_FIELDS, ResearchStore, controlled_change
from harness.experiment import validate
from proposer import tools
from proposer.qwen_proposer import extract_content_writes, final_delivery_messages
from research_harness import DeliveryChecks

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = "class Candidate:\n    tier = 'T0'\n    C = 1.0\n    def fit(self, x):\n        return x\n    def score(self, x):\n        return x\nPROGRAM = Candidate\n"


class GlobalResearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'programs').mkdir()
        self.store = ResearchStore(self.root)
        self.spec = json.loads((HERE / 'fixtures/spec_research_v2_2.json').read_text())

    def add(self, name, slot=1, value=.8, outcome='accepted', iteration=1, question='q', **extra):
        self.store.assign(name, dict(slot=slot, question_id=question, parent='', iteration=iteration, tier='T0'))
        (self.root / 'programs' / (name + '.py')).write_text(SOURCE)
        row = dict(ok=True, outcome=outcome, joint=value, auc=value, bacc=value,
                   xdev_joint=value, xdev_mean=value, fingerprint=name, **extra)
        self.store.complete(name, row)
        return row

    def assign_child(self, control='parent', mode='controlled'):
        self.store.assign('child', dict(slot=1, parent=control, question_id='q', strategy='global_local', mode=mode, control=control))
        card = {k: 'fixture' for k in CARD_FIELDS}
        card.update(parent_candidate=control, control_candidate=control if mode == 'controlled' else '',
                    knowledge_ids=[], change_target='fit', source_basis='experiment')
        return card

    def memory(self, feedback='aggregate', **policy):
        p = {**self.spec['policy'], **policy}
        return self.store.memory(1, p, feedback, 'global_local')

    def test_global_winner_survives_local_window_and_cross_slot(self):
        winner = self.add('a_winner', slot=0, value=.99)
        self.store.publish('a_winner', {**winner, 'promoted': True})
        for i in range(8):
            self.add(f'b_{i}', iteration=i+2)
        memory = self.memory()
        self.assertEqual(len(memory['recent']), 4)
        self.assertEqual(memory['global_best_observed'][0]['candidate'], 'a_winner')
        self.assertEqual(memory['current_frontier']['candidate'], 'a_winner')
        self.assertEqual(memory['question_anchor']['candidate'], 'b_0')

    def test_rejected_is_a_scored_executable_control(self):
        self.add('parent', outcome='rejected')
        decision = self.store.continuation(1, 'T0', 2, self.spec['policy'], 'aggregate', 4)
        self.assertEqual(decision['mode'], 'controlled')
        self.assertEqual(decision['control'], 'parent')
        self.assertTrue(self.memory()['recent'][0]['control_eligible'])
        self.assertEqual(self.memory()['recent'][0]['measurement_status'], 'scored')

    def test_all_memory_sections_keep_requesting_tier_for_control_eligibility(self):
        row = self.add('parent')
        self.store.publish('parent', {**row, 'promoted': True})
        for tier, expected in [('T0', True), ('T2', False)]:
            memory = self.store.memory(1, self.spec['policy'], 'aggregate', 'global_local', tier)
            sections = [memory['recent'][0], memory['global_best_observed'][0],
                        memory['tier_best']['T0'], memory['promotion_lineage'][0],
                        memory['current_frontier'], memory['question_anchor']]
            self.assertTrue(all(row['control_eligible'] == expected for row in sections))

    def test_failed_parent_wait_and_repair(self):
        self.store.assign('parent', dict(slot=1, question_id='q', iteration=1))
        self.assertIsNone(self.store.continuation(1, 'T0', 2, self.spec['policy'], 'aggregate', 4))
        self.store.complete('parent', {'outcome': 'failed', 'error': 'shape'})
        self.assertEqual(self.store.continuation(1, 'T0', 2, self.spec['policy'], 'aggregate', 4)['mode'], 'repair')

    def test_resume_does_not_wait_for_own_assignment(self):
        self.add('a_parent')
        self.store.assign('b_child', dict(slot=1, question_id='q', iteration=2))
        self.assertEqual(self.store.continuation(1, 'T0', 2, self.spec['policy'], 'aggregate', 4)['parent'], 'a_parent')

    def test_question_retained_on_improvement_and_pivots_on_stagnation(self):
        for i in range(5):
            self.add(f'a_{i}', iteration=i+1, value=.8+i*.01, comparison='source_matched_single_method')
        decision = self.store.continuation(1, 'T0', 6, self.spec['policy'], 'aggregate', 4)
        self.assertEqual(decision['question_id'], 'q')
        for i in range(5, 9):
            self.add(f'a_{i}', iteration=i+1, value=.81, comparison='source_matched_single_method')
        self.assertEqual(self.store.continuation(1, 'T0', 10, self.spec['policy'], 'aggregate', 4)['mode'], 'pivot')

    def test_prediction_duplicates_are_visible_before_publication(self):
        self.add('a')
        row = dict(ok=True, outcome='accepted', auc=.8, bacc=.8, joint=.8, xdev_joint=.8, xdev_mean=.8, fingerprint='a')
        self.store.assign('b', dict(slot=1, question_id='q', iteration=2, tier='T0'))
        (self.root / 'programs/b.py').write_text(SOURCE)
        self.store.complete('b', row)
        self.assertEqual(self.memory()['recent'][-1]['duplicate_prediction_of'], 'a')
        self.assertEqual(self.store.continuation(1, 'T0', 3, self.spec['policy'], 'aggregate', 4)['mode'], 'revise')

    def test_feedback_ablations_do_not_leak_hidden_rank_or_promotions(self):
        a = self.add('a', value=.9)
        b = self.add('b', value=.8)
        self.store.publish('b', {**b, 'promoted': True, 'promotion_refused': 'private-selection-marker'})
        dev = self.memory('dev')
        self.assertEqual(dev['global_best_observed'][0]['candidate'], 'a')
        for key in ('xdev', 'promoted', 'private-selection-marker', 'selection', 'current_frontier'):
            self.assertNotIn(key, json.dumps(dev))
        none = self.memory('none', research=False, observations=False)
        for key in ('joint', 'global_best', 'duplicate', 'metrics'):
            self.assertNotIn(key, json.dumps(none))
        self.assertEqual(self.memory(history=False), {'history': 'withheld', 'observations': []})

    def test_research_ablation_preserves_global_search_without_cards(self):
        self.add('a', slot=0)
        self.assertEqual(len(self.memory(research=False)['recent']), 1)
        self.assertNotIn('hypothesis', json.dumps(self.memory(research=False)))
        self.assertEqual(self.store.continuation(1, 'T0', 2, {**self.spec['policy'], 'research': False}, 'aggregate', 4)['mode'], 'explore')

    def test_source_claim_requires_actual_read_and_experiment_control_does_not(self):
        self.add('parent')
        card = self.assign_child()
        card['source_basis'] = 'source'
        with self.assertRaisesRegex(ValueError, 'read_source'):
            self.store.card('child', card)
        self.store.source_read('child', {'repo': 'fixture', 'commit': 'abc', 'file': 'loss.py', 'start': 1})
        self.store.card('child', card)

    def test_controlled_slot_cannot_silently_become_exploration(self):
        self.add('parent')
        card = self.assign_child()
        card['control_candidate'] = ''
        with self.assertRaisesRegex(ValueError, 'assigned executable control'):
            self.store.card('child', card)

    def test_controlled_content_copies_source_and_preserves_unrelated_methods(self):
        self.add('parent')
        self.store.card('child', self.assign_child())
        def write(name, source):
            (self.root / 'programs' / (name + '.py')).write_text(source)
            return 'WROTE imports cleanly'
        with patch.object(session, 'ROOT', self.root), patch.object(tools, 'ROOT', str(self.root)), \
             patch.object(session, 'experiment', return_value={'spec': self.spec}), patch.object(tools, 'write_program', side_effect=write):
            token = session.CURRENT.set('child')
            try:
                tools.write_controlled_program('child', 'def fit(self, x):\n    return x * 2')
                with self.assertRaises(tools.ToolError):
                    tools.write_controlled_program('child', 'import os\ndef fit(self, x): return x')
            finally:
                session.CURRENT.reset(token)
        self.assertEqual((self.root / 'programs/child.py').read_text(), SOURCE.replace('def fit(self, x):\n        return x', 'def fit(self, x):\n        return x * 2'))
        self.assertTrue(self.store.delivery_contract('child')[0])
        (self.root / 'programs/child.py').write_text(SOURCE.replace('C = 1.0', 'C = 2.0'))
        calls = []
        delivery = DeliveryChecks(self.root, 'child', lambda spent: calls.append(spent), 120)
        self.assertFalse(delivery(['child'])[0])
        self.assertEqual(calls, [])
        self.assertEqual(len(delivery.report()['contract_checks']), 1)

    def test_single_attribute_ablation_is_checked(self):
        a, b = self.root / 'a.py', self.root / 'b.py'
        a.write_text(SOURCE)
        b.write_text(SOURCE.replace('C = 1.0', 'C = 0.0'))
        self.assertTrue(controlled_change(a, b, 'attr:C'))
        b.write_text(b.read_text().replace("tier = 'T0'", "tier = 'T1'"))
        self.assertFalse(controlled_change(a, b, 'attr:C'))

    def test_control_marker_survives_final_delivery_projection(self):
        text = 'WRITE_CONTROLLED_PROGRAM child\n```python\nC = 0.0\n```'
        self.assertEqual(extract_content_writes(text), [('WRITE_CONTROLLED_PROGRAM', 'child', 'C = 0.0')])
        messages = [{'role': 'system', 'content': 'contract'}, {'role': 'user', 'content': 'task'}]
        out = final_delivery_messages(messages, {'control_candidate': 'parent', 'source_basis': 'experiment'}, 'child', 10000, strict_control=True)
        self.assertIn('WRITE_CONTROLLED_PROGRAM child', out[-1]['content'])

    def test_exploration_can_combine_changes_without_claiming_a_matched_control(self):
        self.add('parent')
        card = self.assign_child(mode='explore')
        card['control_candidate'] = 'parent'
        self.store.card('child', card)
        (self.root / 'programs/child.py').write_text(SOURCE.replace('C = 1.0', 'C = 2.0').replace('return x', 'return x * 3'))
        valid, reason = self.store.delivery_contract('child')
        self.assertTrue(valid)
        self.assertIn('Exploratory comparison', reason)
        self.assertFalse(controlled_change(self.root / 'programs/parent.py', self.root / 'programs/child.py', 'fit'))
        messages = [{'role': 'system', 'content': 'contract'}, {'role': 'user', 'content': 'task'}]
        projected = final_delivery_messages(messages, card, 'child', 10000)
        self.assertIn('exactly WRITE_PROGRAM child', projected[-1]['content'])

    def test_strategy_is_frozen_and_legacy_remains_valid(self):
        validate(self.spec)
        legacy = copy.deepcopy(self.spec)
        del legacy['research']['strategy']
        validate(legacy)
        self.spec['research']['strategy'] = 'unvalidated'
        with self.assertRaises(ValueError):
            validate(self.spec)

    def test_legal_set_views_cannot_break_global_memory_serialization(self):
        self.add('parent')
        path = self.root / 'programs/parent.py'
        path.write_text(SOURCE.replace("tier = 'T0'", "tier = 'T0'\n    views = {'raw'}"))
        encoded = json.dumps(self.memory(), allow_nan=False)
        self.assertIn('dynamic: inspect source', encoded)

    def test_cross_tier_winner_is_visible_but_cannot_be_a_strict_control(self):
        self.add('parent')
        self.store.assign('child', dict(slot=0, tier='T2', parent='', question_id='new', strategy='global_local', mode='explore'))
        card = {k: 'fixture' for k in CARD_FIELDS}
        card.update(parent_candidate='', control_candidate='parent', knowledge_ids=[], source_basis='experiment')
        with self.assertRaisesRegex(ValueError, 'Cross-tier recipes'):
            self.store.card('child', card)
        card['control_candidate'] = ''
        self.store.card('child', card)
        memory = self.store.memory(0, self.spec['policy'], 'aggregate', 'global_local', 'T2')
        winner = memory['global_best_observed'][0]
        self.assertEqual(winner['candidate'], 'parent')
        self.assertFalse(winner['control_eligible'])
        self.assertEqual(winner['control_tier'], 'T0')


if __name__ == '__main__':
    unittest.main()
