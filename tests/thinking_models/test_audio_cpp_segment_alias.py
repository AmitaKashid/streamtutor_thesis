"""Check that both Chatterbox choices deliver complete audio per segment."""
import io
import json
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from tts.audio_cpp_factory import build_audio_cpp_engine
from tts.base_engine import StreamingTextChunk


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, body, content_type):
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health':
            value = {'status': 'ok'}
        else:
            value = {'data': [{'id': 'streamtutor-chatterbox', 'family': 'chatterbox',
                               'task': 'tts', 'mode': 'offline'}]}
        self.reply(json.dumps(value).encode(), 'application/json')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(body)
        data = io.BytesIO()
        with wave.open(data, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(b'\x00\x00' * 4)
        self.reply(data.getvalue(), 'audio/wav')


class SegmentAliasTest(unittest.TestCase):
    def test_both_choices_send_offline_requests_per_text_segment(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.daemon_threads = True
        server.requests = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}'
            with patch.dict('os.environ', {'AUDIOCPP_BASE_URL': url}):
                for name in ('chatterbox', 'chatterbox_stream'):
                    engine = build_audio_cpp_engine(name)
                    engine.load()
                    chunks = list(engine.stream_text([StreamingTextChunk('First.', flush=True),
                                                      StreamingTextChunk('Second.', is_final=True)]))
                    self.assertEqual(len(chunks), 2)
            self.assertEqual([x['input'] for x in server.requests], ['First.', 'Second.'] * 2)
            self.assertTrue(all(x['model'] == 'streamtutor-chatterbox' and x['response_format'] == 'wav'
                                and 'stream_format' not in x for x in server.requests))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == '__main__':
    unittest.main()
