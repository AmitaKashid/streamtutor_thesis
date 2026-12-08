"""Exercise cancellation and completion against a real local NDJSON server."""
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from llm.llmcli.providers.base import GenerationLengthLimitError
from llm.llmcli.providers.remote_http import RemoteHTTPProvider


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *_): pass
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.server.started.set()
        if self.server.mode == 'before_headers':
            self.server.release.wait(3)
        self.send_response(200)
        self.send_header('Content-Type', 'application/x-ndjson')
        self.send_header('Connection', 'close')
        self.end_headers()
        try:
            if self.server.mode == 'before_data':
                self.server.release.wait(3)
            for event in self.server.events:
                self.wfile.write((json.dumps(event) + '\n').encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        self.close_connection = True


class LegacyCancelTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.server.mode = 'ok'
        self.server.started = threading.Event()
        self.server.release = threading.Event()
        self.server.events = [{'delta': 'Hello '}, {'delta': 'world.'},
                              {'done': True, 'finish_reason':'stop', 'metrics': {'legacyBatchedEvalSeconds': .2}}]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.provider = RemoteHTTPProvider(f'http://127.0.0.1:{self.server.server_port}',
                                           connect_timeout=1, read_timeout=3)

    def tearDown(self):
        self.server.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_completion_and_native_metrics(self):
        metrics = []
        result = list(self.provider.stream_with_cancel_metrics('question', threading.Event(), metrics.append))
        self.assertEqual(''.join(result), 'Hello world.')
        self.assertEqual(metrics, [{'legacyBatchedEvalSeconds': .2}])

    def test_cancel_before_headers_and_before_first_token(self):
        for mode in ('before_headers', 'before_data'):
            with self.subTest(mode=mode):
                self.server.mode = mode
                self.server.started.clear()
                self.server.release.clear()
                cancel = threading.Event()
                output, errors = [], []
                def consume():
                    try: output.extend(self.provider.stream_with_cancel_metrics('q', cancel))
                    except Exception as exc: errors.append(exc)
                worker = threading.Thread(target=consume)
                worker.start()
                self.assertTrue(self.server.started.wait(2))
                time.sleep(.15)
                cancel.set()
                worker.join(1)
                self.server.release.set()
                self.assertFalse(worker.is_alive(), 'cancellation did not interrupt the HTTP wait')
                self.assertEqual(output, [])
                self.assertEqual(errors, [])

    def test_reports_slow_first_response_once(self):
        self.server.mode = 'before_data'
        notices, output = [], []
        cancel = threading.Event()
        ready = threading.Event()
        def notice(seconds):
            notices.append(seconds)
            ready.set()
        with patch('llm.llmcli.providers.remote_http.SLOW_LLM_WARNING_S', .05):
            worker = threading.Thread(target=lambda: output.extend(
                self.provider.stream_with_cancel_metrics('q', cancel, on_wait=notice)))
            worker.start()
            self.assertTrue(ready.wait(2))
            self.server.release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(notices), 1)
        self.assertEqual(''.join(output), 'Hello world.')

    def test_length_and_incomplete_stream_are_not_reported_as_success(self):
        self.server.events = [{'delta':'partial'}, {'done':True, 'finish_reason':'length'}]
        with self.assertRaises(GenerationLengthLimitError):
            list(self.provider.stream_with_cancel_metrics('q', threading.Event()))
        self.server.events = [{'delta':'partial'}]
        with self.assertRaisesRegex(RuntimeError, 'without completion'):
            list(self.provider.stream_with_cancel_metrics('q', threading.Event()))

    def test_tutor_pipeline_drains_partial_speech_on_real_length_event(self):
        from test_speech_text_segments import run_pipeline, StreamingTTS
        self.server.events = [{'delta':'First sentence.'}, {'delta':'Second sentence.'},
                              {'done':True, 'finish_reason':'length'}]
        tts = StreamingTTS()
        evaluated = []
        events = run_pipeline('stream-input', tts, llm=self.provider, immediate=True,
            evaluation_sink=lambda candidate, status: evaluated.append((candidate, status)))
        self.assertEqual([r[0].strip() for r in tts.requests], ['First sentence.', 'Second sentence.'])
        self.assertIn('generation_truncated', [e['type'] for e in events])
        self.assertIn('audio_done', [e['type'] for e in events])
        self.assertNotIn('audio_stop', [e['type'] for e in events])
        self.assertEqual(evaluated[0][1], 'truncated')
        self.assertFalse(evaluated[0][0].generation_completed)


if __name__ == '__main__': unittest.main()
