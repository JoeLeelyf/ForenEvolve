import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from openai.types.chat import ChatCompletion
from harness import session
from harness.research import CARD_FIELDS, ResearchStore
from proposer import tools as tool_module
from proposer.qwen_proposer import QwenProposer, extract_content_writes


def response(content='', calls=None, finish='stop', tokens=12):
    return ChatCompletion(id='fixture', created=0, model='fixture', object='chat.completion',
        choices=[{'index': 0, 'finish_reason': finish,
                  'message': {'role': 'assistant', 'content': content, 'tool_calls': calls}}],
        usage={'prompt_tokens': 100, 'completion_tokens': tokens, 'total_tokens': 100+tokens})


class DeliveryTests(unittest.TestCase):
    def test_blank_line_before_code_fence_is_a_valid_delivery(self):
        writes = extract_content_writes('WRITE_PROGRAM candidate\n\n```python\nPROGRAM = object\n```')
        self.assertEqual(writes, [('WRITE_PROGRAM', 'candidate', 'PROGRAM = object')])

    def test_truncated_arguments_are_not_replayed_and_missing_delivery_is_repaired(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec = {'policy': {'literature': False, 'sources': False, 'history': False}}
            store = ResearchStore(root)
            store.assign('candidate', {'slot': 0, 'question_id': 'q', 'parent': ''})
            card = {k: 'fixture' for k in CARD_FIELDS}
            card.update(parent_candidate='', control_candidate='', knowledge_ids=[])
            calls = [{'id': 'a', 'type': 'function', 'function': {'name': 'record_research', 'arguments': '{"question":"cut'}}]
            good = [{'id': 'b', 'type': 'function', 'function': {'name': 'record_research', 'arguments': json.dumps(card)}}]
            replies = iter([response(calls=calls, finish='tool_calls'), response(),
                            response(calls=good, finish='tool_calls'),
                            response('WRITE_PROGRAM candidate\n```python\nPROGRAM = object\n```')])
            requests = []
            def create(**kwargs):
                for m in kwargs['messages']:
                    for call in m.get('tool_calls', []):
                        json.loads(call['function']['arguments'])
                requests.append(json.loads(json.dumps({k:v for k,v in kwargs.items() if k!='timeout'})))
                return next(replies)
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            with patch.object(session, 'ROOT', root), patch.object(tool_module, 'ROOT', td), \
                 patch.object(session, 'experiment', return_value={'spec': spec}), \
                 patch('proposer.qwen_proposer.OpenAI', return_value=client), \
                 patch.dict('proposer.qwen_proposer.CONTENT_WRITERS', {'WRITE_PROGRAM': lambda *args: 'WROTE candidate; imports cleanly'}):
                tool_module.set_session_tag('candidate')
                result = QwenProposer(api_style='vllm').run('system', 'task', str(root/'trace.jsonl'),
                                                          max_turns=8, completion_budget=3000)
            self.assertEqual(result.written, ['candidate'])
            self.assertIsNotNone(store.get('cards', 'candidate'))
            self.assertEqual(result.stats.tool_call_errors, 1)
            self.assertIn('tools', requests[1])
            self.assertEqual(result.stats.completion_tokens, 48)


if __name__ == '__main__':
    unittest.main()
