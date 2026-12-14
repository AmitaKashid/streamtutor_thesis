"""The opt-in model check must not contact or mutate real services in tests."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_visual_models as check


class VisualModelsCheckTests(unittest.TestCase):
    def test_running_models_use_their_production_protocol(self):
        calls = []
        class Legacy:
            def __init__(self, url, **kwargs): calls.append(('legacy', url))
            def stream(self, prompt):
                calls.append(('prompt', prompt))
                yield 'Answer.'
        class Thinking:
            def __init__(self, url, **kwargs): calls.append(('thinking', url))
            def stream_with_cancel(self, prompt, event, **kwargs):
                calls.append(('prompt', prompt))
                calls.append(('thinking_enabled', kwargs['thinking_enabled']))
                yield 'A tree.\n```tutor-tree\n{}\n```'
        with patch('llm.llmcli.providers.remote_http.RemoteHTTPProvider', Legacy), \
             patch('llm.llmcli.providers.thinking_http.ThinkingHTTPProvider', Thinking):
            a = check.sample('llama3_8b_q4', 'source')
            b = check.sample('qwen3_5_9b_q6', 'tree')
        self.assertEqual(a['status'], 'complete')
        self.assertIn('Synthetic reference table: I30', calls[1][1])
        self.assertIn(('thinking_enabled', False), calls)
        self.assertEqual(b['visual_fences'], ['tutor-tree'])
        self.assertIn('```tutor-tree-invalid', b['presented_answer'])
        self.assertNotIn('Weekend plan', calls[-2][1])
        self.assertEqual(b['evidence'], 'none')
        self.assertIsNotNone(b['first_answer_seconds'])
        self.assertIsNotNone(b['first_presented_seconds'])
        self.assertTrue(b['prompt_sha256'])

    def test_checks_each_reachable_model_and_never_overwrites(self):
        class Result:
            stdout = json.dumps({'status':'complete', 'answer':'Example', 'visual_fences':[]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'visuals.jsonl'
            args = ['--output', str(path), '--models', 'llama3_8b_q4', 'qwen3_5_9b_q6', '--cases', 'tree']
            with patch.object(check, 'healthy', side_effect=[True, False]) as health, \
                 patch.object(check.subprocess, 'run', return_value=Result()) as run, \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(check.main(args), 1)
                rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
                self.assertEqual([row['status'] for row in rows], ['complete', 'unavailable'])
                self.assertEqual(run.call_count, 1)
                before = path.read_bytes()
                self.assertEqual(check.main(args), 1)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(health.call_count, 2)

    def test_timed_out_model_does_not_stop_remaining_checks(self):
        class Result:
            stdout = json.dumps({'status':'complete', 'answer':'Example'})
        with tempfile.TemporaryDirectory() as tmp:
            args = ['--output', str(Path(tmp) / 'out.jsonl'), '--models', 'llama3_8b_q4', '--cases', 'tree', 'matrix']
            with patch.object(check, 'healthy', return_value=True), \
                 patch.object(check.subprocess, 'run', side_effect=[subprocess.TimeoutExpired('test', 10), Result()]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(check.main(args), 1)
            rows = [json.loads(line) for line in (Path(tmp) / 'out.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([row['status'] for row in rows], ['timeout', 'complete'])


if __name__ == '__main__':
    unittest.main()
