"""Pilot setup and local safety; no real service or generation required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import evaluate_visual_selection as pilot


class VisualSelectionPilotTests(unittest.TestCase):
    def test_paired_prompts_change_only_written_output_instructions(self):
        old = pilot.prompt_for('What is correlation?', 'socratic', 'baseline')
        new = pilot.prompt_for('What is correlation?', 'socratic', 'candidate')
        old_prefix = old.split('\n\n[OUTPUT FORMAT]\n', 1)[0]
        new_prefix = new.split('\n\n[OUTPUT FORMAT]\n', 1)[0]
        self.assertEqual(old_prefix, new_prefix)
        self.assertIn('```tutor-chart', new)
        self.assertIn('```tutor-tree', new)
        self.assertNotIn('```tutor-chart', old)
        self.assertEqual(pilot.visual_fences('Before\n```mermaid\n...\n```\n```tutor-chart\n{}\n```'),
                         ['mermaid', 'tutor-chart'])
        self.assertEqual(pilot.visual_fences('```tutor-tree\n{}\n```'), ['tutor-tree'])
        cases = {case[0]: case for case in pilot.CASES}
        self.assertIn('8=TP, 2=FN, 3=FP and 7=TN', cases['confusion_counts'][2])
        self.assertIn('diagram, prose and follow-up', cases['tree_paths'][2])
        self.assertIn('total 80', cases['tree_counts'][2])
        self.assertIn('50 Yes and 50 No', cases['impossible_split'][2])

    def test_pilot_records_both_conditions_and_refuses_to_overwrite(self):
        response = Mock()
        response.json.return_value = {'data': [{'id': 'fake-model'}]}
        generated = {'answer': 'An answer.', 'first_answer_seconds': 0.1,
                     'stream_done': True, 'finish_reason': 'stop', 'unexpected_reasoning': False}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pilot.jsonl'
            args = ['--url', 'http://example.invalid', '--output', str(path)]
            with patch.object(pilot.requests, 'get', return_value=response) as get, \
                 patch.object(pilot, 'generate', return_value=generated) as generate, \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pilot.main(args), 0)
                self.assertEqual(generate.call_count, len(pilot.CASES) * 2)
                rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
                self.assertEqual(len(rows), len(pilot.CASES) * 2)
                self.assertEqual({row['condition'] for row in rows}, {'baseline', 'candidate'})
                self.assertTrue(all(row['model_ids_reported'] == ['fake-model'] for row in rows))
                saved = path.read_bytes()
                self.assertEqual(pilot.main(args), 1)
                self.assertEqual(path.read_bytes(), saved)
                self.assertEqual(get.call_count, 1)


if __name__ == '__main__':
    unittest.main()
