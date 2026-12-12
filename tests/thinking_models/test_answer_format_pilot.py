"""The comparison makes paired requests and preserves evaluation provenance."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prompts.common import PROMPT_SET_VERSION, VOICE_POLICY, WRITTEN_POLICY
from scripts import evaluate_answer_formats as pilot


class AnswerFormatPilotTests(unittest.TestCase):
    def test_pairs_each_style_and_refuses_to_replace_results(self):
        response = type('Response', (), {'raise_for_status': lambda self: None,
                                        'json': lambda self: {'data': [{'id': 'example-model'}]}})()
        seen = []
        def fake_generate(_url, prompt):
            seen.append(prompt)
            return {'answer': 'An example answer.', 'finish_reason': 'stop',
                    'stream_done': True, 'unexpected_reasoning': False}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'formats.jsonl'
            argv = ['--url', 'http://localhost:8008', '--output', str(output), '--style', 'all', '--case', 'intro']
            with patch.object(pilot.requests, 'get', return_value=response), \
                 patch.object(pilot, 'generate', side_effect=fake_generate), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pilot.main(argv), 0)
            rows = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(rows), 8)
            self.assertEqual({(row['style'], row['answer_format']) for row in rows},
                             {(style, mode) for style in pilot.STYLES for mode in ('spoken', 'written')})
            self.assertTrue(all(row['prompt_version'] == PROMPT_SET_VERSION and row['complete'] for row in rows))
            self.assertTrue(all(len(row['prompt_sha256']) == 64 for row in rows))
            for row, prompt in zip(rows, seen):
                self.assertIn(VOICE_POLICY if row['answer_format'] == 'spoken' else WRITTEN_POLICY, prompt)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pilot.main(argv), 1)
            self.assertEqual(len(seen), 8)

    def test_incomplete_responses_are_reported(self):
        response = type('Response', (), {'raise_for_status': lambda self: None,
                                        'json': lambda self: {'data': [{'id': 'example-model'}]}})()
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(pilot.requests, 'get', return_value=response), \
             patch.object(pilot, 'generate', return_value={'stream_done': True, 'finish_reason': 'length', 'answer': 'partial'}), \
             contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / 'partial.jsonl'
            self.assertEqual(pilot.main(['--url', 'http://localhost:8008', '--output', str(output), '--case', 'intro']), 1)
            self.assertTrue(all(not json.loads(line)['complete'] for line in output.read_text().splitlines()))


if __name__ == '__main__':
    unittest.main()
