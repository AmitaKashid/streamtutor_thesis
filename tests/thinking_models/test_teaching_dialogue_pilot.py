import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import evaluate_teaching_dialogue as pilot
from prompts.common import PROMPT_SET_VERSION


class TeachingDialoguePilotTests(unittest.TestCase):
    def test_comparison_records_pairs_and_does_not_claim_quality(self):
        response = type('Response', (), {
            'raise_for_status': lambda self: None,
            'json': lambda self: {'data': [{'id': 'example-model'}]},
        })()
        result = {'answer': 'A concise example. What would you predict?', 'finish_reason': 'stop',
                  'stream_done': True, 'unexpected_reasoning': False}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'pilot.jsonl'
            with patch.object(pilot.requests, 'get', return_value=response), \
                 patch.object(pilot, 'generate', return_value=result) as generate, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pilot.main(['--output', str(output)]), 0)
            rows = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(rows), 10)
            self.assertEqual(generate.call_count, 10)
            self.assertEqual({row['version'] for row in rows}, {'pedagogy-v1.4.0', PROMPT_SET_VERSION})
            self.assertEqual({row['case_id'] for row in rows},
                             {'intro', 'followup', 'slide_data', 'no_questions', 'detail'})
            self.assertTrue(all(row['rag_mode'] == 'fixed_slide_not_live_retrieval' for row in rows))
            self.assertTrue(all(row['ends_in_question_mark'] and row['word_count'] == 7 for row in rows))
            self.assertTrue(all(row['human_review'] for row in rows))
            self.assertTrue(all('quality_score' not in row for row in rows))
            self.assertTrue(all(row['example_context'] == ('source' if row['case_id'] == 'slide_data' else 'everyday')
                                for row in rows if row['version'] == PROMPT_SET_VERSION))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pilot.main(['--output', str(output)]), 1)

    def test_evidence_contains_actual_non_binary_i9_and_responses(self):
        text = pilot.evidence()
        self.assertIn('Id I2 I15 I30 I22 I31 I9 I26 Response', text)
        self.assertIn('#1 f VH yes better no r no yes', text)
        self.assertIn('#4 f VH yes worse no b no yes', text)
        self.assertIn('#2 m M no better no b yes no', text)
        self.assertIn('#15 m L no no effect no l yes no', text)


if __name__ == '__main__':
    unittest.main()
