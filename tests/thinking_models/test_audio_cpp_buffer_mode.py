"""Verify playback policy follows the audio.cpp server, not the UI model."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tts.audio_cpp_engine import AudioCppConfig, AudioCppEngine


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        value = ({'status': 'ok', 'backend': self.server.backend} if self.path == '/health' else
                 {'data': [{'id': 'streamtutor-qwen3', 'family': 'qwen3_tts',
                            'task': 'tts', 'mode': 'streaming'}]})
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class BufferModeTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.server.backend = 'cpu'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def engine(self, policy='auto'):
        engine = AudioCppEngine(AudioCppConfig(base_url=self.url, model='streamtutor-qwen3',
                                               family='qwen3_tts', playback_buffer=policy))
        engine.load()
        return engine

    def test_cpu_auto_buffers_and_request_voice_copies_policy(self):
        engine = self.engine()
        self.assertTrue(engine.buffer_segment_playback)
        self.assertTrue(engine.with_voice('Ryan', 'en').for_request().buffer_segment_playback)

    def test_gpu_auto_keeps_incremental_playback(self):
        self.server.backend = 'cuda'
        self.assertFalse(self.engine().buffer_segment_playback)

    def test_explicit_policy_overrides_auto_and_invalid_values_fail(self):
        self.assertFalse(self.engine('immediate').buffer_segment_playback)
        self.server.backend = 'cuda'
        self.assertTrue(self.engine('segment').buffer_segment_playback)
        with self.assertRaisesRegex(ValueError, 'AUDIOCPP_PLAYBACK_BUFFER'):
            self.engine('bad')

    def test_auto_uses_bounded_short_lead_for_cuda_and_cpu_kokoro(self):
        def policy(family, backend, mode='streaming', setting='auto'):
            engine = AudioCppEngine(AudioCppConfig(base_url=self.url, family=family,
                                                   mode=mode, playback_buffer=setting))
            engine._server_backend = backend
            return engine.segment_prebuffer_seconds
        self.assertEqual(policy('kokoro_tts', 'cpu'), .6)
        self.assertIsNone(policy('voxtral_tts', 'cpu'))
        self.assertEqual(policy('kokoro_tts', 'cuda'), .25)
        self.assertEqual(policy('breeze_tts', 'cuda'), .25)
        self.assertIsNone(policy('kokoro_tts', 'cpu', setting='segment'))
        self.assertIsNone(policy('kokoro_tts', 'cpu', mode='offline'))
        self.assertIsNone(policy('kokoro_tts', 'cuda', setting='immediate'))
        engine = AudioCppEngine(AudioCppConfig(base_url=self.url))
        engine._server_backend = 'cuda'
        self.assertEqual(engine.segment_prebuffer_max_wait_ms, 300)


if __name__ == '__main__':
    unittest.main()
