"""Exercise the audio.cpp wire protocol over a local, deterministic HTTP server."""
import base64
import ast
import json
import io
import sys
import threading
import time
import unittest
import wave
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from tts.audio_cpp_engine import AudioCppConfig, AudioCppEngine
from tts.audio_cpp_factory import build_audio_cpp_engine
from tts.base_engine import StreamingTextChunk
from test_speech_text_segments import run_pipeline


def audio_event(samples):
    raw = np.asarray(samples, dtype="<i2").tobytes()
    return {"type": "speech.audio.delta", "audio": base64.b64encode(raw).decode()}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def send_json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok", "backend": getattr(self.server, 'backend', None)})
        elif self.path in {"/v1/models", "/v1/models?include_params=true"}:
            self.send_json(200, {"data": [self.server.entry]})
        else:
            self.send_json(404, {"error": "unknown endpoint"})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(payload)
        self.server.request_started.set()
        if self.server.mode == 'hold_first' and len(self.server.requests) == 1:
            self.server.release_first.wait(3)
        if self.server.mode == "slow_headers":
            time.sleep(1.3)
        if self.server.mode == "http_error":
            self.send_json(503, {"error": "server_busy"})
            return
        if self.server.mode == "cuda_oom":
            self.send_json(500, {"error": "CUDA out of memory"})
            return
        if self.server.mode in {"busy_then_ok", "always_busy", "busy_after_audio"}:
            if self.server.mode != "busy_then_ok" or len(self.server.requests) <= 2:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                if self.server.mode == "busy_after_audio":
                    self.wfile.write(f"data: {json.dumps(audio_event([1, 2]))}\n\n".encode())
                error = {'type': 'error', 'error': {'message': "cannot load model 'x': max_loaded_models=1 and every loaded model is busy; retry later"}}
                self.wfile.write(f"data: {json.dumps(error)}\n\n".encode())
                self.wfile.flush()
                self.close_connection = True
                return
        if payload.get("response_format") == "wav":
            data = io.BytesIO()
            with wave.open(data, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(22050 if self.server.mode == "wrong_rate" else 24000)
                wav.writeframes(np.asarray([-32768, 0, 16384], dtype="<i2").tobytes())
            raw = data.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try: self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError): pass
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.server.mode == "no_events":
                return
            if self.server.mode == "bad_json":
                self.wfile.write(b'data: {broken}\n\n')
                self.wfile.flush()
                return
            events = self.server.events
            for idx, event in enumerate(events):
                body = event if isinstance(event, str) else json.dumps(event)
                self.wfile.write(f"data: {body}\n\n".encode())
                self.wfile.flush()
                if idx == 0 and self.server.mode == "slow_between":
                    self.server.first_sent.set()
                    time.sleep(1.3)
            self.server.sent_all.set()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True


class AudioCppEngineTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.entry = {"id": "streamtutor-tts", "task": "tts", "mode": "streaming"}
        self.server.mode = "ok"
        self.server.requests = []
        self.server.request_started = threading.Event()
        self.server.first_sent = threading.Event()
        self.server.release_first = threading.Event()
        self.server.sent_all = threading.Event()
        self.server.events = [audio_event([-32768, 0, 16384]), audio_event([8192, -8192]),
                              {"type": "speech.audio.done"}, "[DONE]"]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.cfg = AudioCppConfig(base_url=f"http://127.0.0.1:{self.server.server_port}",
                                  idle_timeout_s=2, voice="af_heart", options={"seed": 42})
        self.engine = AudioCppEngine(self.cfg)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def collect(self, text="Hello there."):
        return list(self.engine.stream_text([StreamingTextChunk(text, flush=True)]))

    def test_kokoro_speed_requires_declared_server_support(self):
        self.server.entry = {"id": "streamtutor-tts", "family": "kokoro_tts", "task": "tts", "mode": "streaming"}
        engine = AudioCppEngine(replace(self.cfg, family="kokoro_tts", speed=0.95))
        with self.assertRaisesRegex(RuntimeError, "does not declare speech speed"):
            engine.load()
        self.server.entry["params"] = [{"name": "speed", "type": "float"}]
        engine.load()
        list(engine.stream_text([StreamingTextChunk("Hello.", flush=True)]))
        self.assertEqual(self.server.requests[-1]["speed"], 0.95)
        default = AudioCppEngine(replace(self.cfg, family="kokoro_tts"))
        self.assertNotIn("speed", default._payload("Hello.", None))

    def test_registration_stream_format_and_pcm(self):
        self.engine.load()
        chunks = self.collect()
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0][1], 24000)
        np.testing.assert_allclose(chunks[0][0][:, 0], [-1, 0, .5])
        self.assertEqual(chunks[0][0].shape, (3, 1))
        self.assertEqual(self.server.requests[0], {
            "model": "streamtutor-tts", "input": "Hello there.", "voice": "af_heart",
            "response_format": "pcm", "stream_format": "sse", "options": {"seed": 42},
        })

    def test_flushes_separate_text_segments(self):
        chunks = list(self.engine.stream_text([
            StreamingTextChunk("Hello "), StreamingTextChunk("world.", flush=True),
            StreamingTextChunk("Final tail", is_final=True),
        ]))
        self.assertEqual(len(chunks), 4)
        self.assertEqual([r["input"] for r in self.server.requests], ["Hello world.", "Final tail"])

    def test_incomplete_stream_and_invalid_audio_fail(self):
        for events, message in [
            ([audio_event([1, 2])], "completion markers"),
            ([{"type": "speech.audio.delta", "audio": "!"}], "base64"),
            ([{"type": "speech.audio.delta", "audio": "AQ=="}], "PCM16"),
            ([{"type": "speech.audio.done"}, "[DONE]"], "completion markers"),
            ([{"type": "error", "error": {"message": "bad model"}}], "bad model"),
        ]:
            with self.subTest(message=message):
                self.server.events = events
                with self.assertRaisesRegex(RuntimeError, message):
                    self.collect()

    def test_http_and_json_errors_surface(self):
        self.server.mode = "http_error"
        self.engine = AudioCppEngine(replace(self.cfg, busy_wait_s=0))
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.collect()
        self.server.mode = "bad_json"
        with self.assertRaisesRegex(RuntimeError, "invalid SSE JSON"):
            self.collect()

    def test_busy_sse_retries_then_emits_each_audio_chunk_once(self):
        self.server.mode = 'busy_then_ok'
        chunks = self.collect()
        self.assertEqual(len(self.server.requests), 3)
        self.assertEqual(len(chunks), 2)

    def test_busy_after_audio_never_replays_partially_spoken_segment(self):
        self.server.mode = 'busy_after_audio'
        received = []
        with self.assertRaisesRegex(RuntimeError, 'every loaded model is busy'):
            for chunk in self.engine.stream_text([StreamingTextChunk('Hello.', flush=True)]):
                received.append(chunk)
        self.assertEqual(len(received), 1)
        self.assertEqual(len(self.server.requests), 1)

    def test_cancellation_interrupts_busy_retry(self):
        self.server.mode = 'always_busy'
        cancelled = threading.Event()
        self.engine.set_cancel_event(cancelled)
        result = []
        worker = threading.Thread(target=lambda: result.extend(self.collect()))
        worker.start()
        self.assertTrue(self.server.request_started.wait(2))
        cancelled.set()
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [])

    def test_requests_to_one_server_are_serialized_and_a_waiting_turn_can_cancel(self):
        self.server.mode = 'hold_first'
        first = AudioCppEngine(self.cfg)
        second = AudioCppEngine(self.cfg)
        cancelled = threading.Event()
        second.set_cancel_event(cancelled)
        first_audio, second_audio, failures = [], [], []
        def collect(engine, target):
            try: target.extend(engine.stream_text([StreamingTextChunk('test', flush=True)]))
            except Exception as exc: failures.append(exc)
        one = threading.Thread(target=collect, args=(first, first_audio))
        two = threading.Thread(target=collect, args=(second, second_audio))
        one.start()
        self.assertTrue(self.server.request_started.wait(2))
        two.start()
        time.sleep(.15)
        self.assertEqual(len(self.server.requests), 1)
        cancelled.set()
        two.join(timeout=1)
        self.assertFalse(two.is_alive())
        self.server.release_first.set()
        one.join(timeout=3)
        self.assertFalse(one.is_alive())
        self.assertFalse(failures)
        self.assertTrue(first_audio)
        self.assertEqual(second_audio, [])
        self.assertEqual(len(self.server.requests), 1)

    def test_registration_rejects_missing_or_offline_model(self):
        self.server.entry["mode"] = "offline"
        with self.assertRaisesRegex(RuntimeError, "mode=streaming"):
            self.engine.load()
        self.server.entry["id"] = "another-model"
        with self.assertRaisesRegex(RuntimeError, "not registered"):
            self.engine.load()

    def test_offline_wav_mode_and_sample_rate_are_verified(self):
        self.server.entry["mode"] = "offline"
        self.engine = AudioCppEngine(AudioCppConfig(base_url=self.cfg.base_url, mode="offline"))
        self.engine.load()
        chunks = self.collect()
        self.assertEqual(len(chunks), 1)
        np.testing.assert_allclose(chunks[0][0][:, 0], [-1, 0, .5])
        self.assertEqual(self.server.requests[-1]["response_format"], "wav")
        self.assertNotIn("stream_format", self.server.requests[-1])
        self.server.mode = "wrong_rate"
        with self.assertRaisesRegex(RuntimeError, "WAV format"):
            self.collect()

    def test_model_family_mismatch_is_not_silently_accepted(self):
        self.server.entry["family"] = "qwen3_tts"
        self.engine = AudioCppEngine(AudioCppConfig(base_url=self.cfg.base_url, family="kokoro_tts"))
        with self.assertRaisesRegex(RuntimeError, "expected 'kokoro_tts'"):
            self.engine.load()

    def test_selected_model_routes_to_its_registered_server_identity(self):
        self.server.entry = {"id": "streamtutor-qwen3", "family": "qwen3_tts",
                             "task": "tts", "mode": "streaming"}
        with patch.dict('os.environ', {'AUDIOCPP_BASE_URL': self.cfg.base_url}):
            engine = build_audio_cpp_engine('qwen3').with_voice('Ryan', 'en')
            engine.load()
            list(engine.stream_text([StreamingTextChunk('Qwen test.', flush=True)]))
        payload = self.server.requests[-1]
        self.assertEqual(payload['model'], 'streamtutor-qwen3')
        self.assertEqual(payload['voice'], 'Ryan')
        self.assertEqual(payload['options']['language'], 'en')

    def test_chatterbox_selection_uses_offline_wav_not_a_streaming_claim(self):
        self.server.entry = {"id": "streamtutor-chatterbox", "family": "chatterbox",
                             "task": "tts", "mode": "offline"}
        with patch.dict('os.environ', {'AUDIOCPP_BASE_URL': self.cfg.base_url}):
            engine = build_audio_cpp_engine('chatterbox')
            engine.load()
            chunks = list(engine.stream_text([StreamingTextChunk('Chatterbox test.', flush=True)]))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(self.server.requests[-1]['model'], 'streamtutor-chatterbox')
        self.assertEqual(self.server.requests[-1]['response_format'], 'wav')
        self.assertNotIn('stream_format', self.server.requests[-1])

    def test_api_selection_reaches_audio_cpp_and_browser_pipeline(self):
        source = (Path(__file__).resolve().parents[2] / 'frontend_api.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        factory = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                       and node.name == 'build_tts_engine')
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), factory], type_ignores=[])
        env = {'build_audio_cpp_engine': build_audio_cpp_engine, 'TTS_BACKEND_NAME': 'kokoro'}
        exec(compile(ast.fix_missing_locations(module), '<api-factory>', 'exec'), env)
        self.server.entry = {"id": "streamtutor-qwen3", "family": "qwen3_tts",
                             "task": "tts", "mode": "streaming"}
        with patch.dict('os.environ', {'AUDIOCPP_BASE_URL': self.cfg.base_url}):
            engine = env['build_tts_engine']('qwen3')
            engine.load()
            events = run_pipeline('stream-input', engine.with_voice('Ryan', 'en'),
                                  pieces=['Hello.'], immediate=True)
        self.assertIn('audio_chunk', [event['type'] for event in events])
        self.assertEqual(self.server.requests[-1]['model'], 'streamtutor-qwen3')
        self.assertEqual(self.server.requests[-1]['voice'], 'Ryan')

    def test_breeze_stream_uses_the_common_adapter_and_emits_audio(self):
        self.server.entry = {"id": "streamtutor-breeze2", "family": "breeze_tts",
                             "task": "tts", "mode": "streaming"}
        with patch.dict('os.environ', {'AUDIOCPP_BREEZE2_BASE_URL': self.cfg.base_url}):
            engine = build_audio_cpp_engine('breeze2')
            engine.load()
            chunks = list(engine.stream_text([StreamingTextChunk('Hello.', flush=True)]))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0][1], 24000)
        request = self.server.requests[-1]
        self.assertEqual(request['model'], 'streamtutor-breeze2')
        self.assertEqual(request['stream_format'], 'sse')
        self.assertEqual(request['response_format'], 'pcm')
        self.assertIn('instruct', request['options'])
        self.assertNotIn('voice', request)
        self.server.mode = 'slow_between'
        self.server.sent_all.clear()
        delivered_before_done = []
        events = run_pipeline('stream-input', engine, pieces=['Hello.'], immediate=True,
                              callback=lambda event, _playback: delivered_before_done.append(
                                  not self.server.sent_all.is_set()) if event['type'] == 'audio_chunk' else None)
        self.assertIn('audio_chunk', [event['type'] for event in events])
        self.assertTrue(delivered_before_done[0])

    def test_all_audio_cpp_models_receive_expanded_spoken_abbreviation(self):
        profiles = (
            ('kokoro', 'streamtutor-tts', 'kokoro_tts', 'streaming'),
            ('qwen3', 'streamtutor-qwen3', 'qwen3_tts', 'streaming'),
            ('voxtral', 'streamtutor-voxtral', 'voxtral_tts', 'streaming'),
            ('breeze2', 'streamtutor-breeze2', 'breeze_tts', 'streaming'),
            ('chatterbox', 'streamtutor-chatterbox', 'chatterbox', 'offline'),
            ('chatterbox_stream', 'streamtutor-chatterbox', 'chatterbox', 'offline'),
        )
        for selection, model, family, mode in profiles:
            with self.subTest(selection=selection):
                self.server.entry = {'id': model, 'family': family, 'task': 'tts', 'mode': mode}
                self.server.requests.clear()
                engine = build_audio_cpp_engine(selection)
                engine.cfg = replace(engine.cfg, base_url=self.cfg.base_url)
                engine.load()
                events = run_pipeline('stream-input', engine,
                                      pieces=['Use a feature (e.g., temperature).'], immediate=True)
                self.assertEqual(self.server.requests[-1]['input'],
                                 'Use a feature (for example, temperature).')
                start = next(event for event in events if event['type'] == 'audio_segment_start')
                self.assertEqual(start['text'], 'Use a feature (for example, temperature). ')

    def test_breeze_reuses_first_completed_phrase_as_a_turn_local_reference(self):
        self.server.entry = {"id": "streamtutor-breeze2", "family": "breeze_tts",
                             "task": "tts", "mode": "streaming"}
        self.server.events = [audio_event([1200] * 24000), {"type": "speech.audio.done"}, "[DONE]"]
        with patch.dict('os.environ', {'AUDIOCPP_BREEZE2_BASE_URL': self.cfg.base_url}):
            engine = build_audio_cpp_engine('breeze2').for_request()
            engine.load()
            list(engine.stream_text([StreamingTextChunk('The first sentence.', flush=True)]))
            list(engine.stream_text([StreamingTextChunk('The next sentence.', flush=True)]))
            next_turn = engine.for_request()
            list(next_turn.stream_text([StreamingTextChunk('A new answer.', flush=True)]))

        first, second, third = self.server.requests
        self.assertNotIn('voice_ref', first)
        self.assertEqual(second['options']['reference_text'], 'The first sentence.')
        self.assertEqual(second['voice_ref']['type'], 'base64')
        with wave.open(io.BytesIO(base64.b64decode(second['voice_ref']['data'])), 'rb') as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getnframes()), (24000, 1, 24000))
        self.assertNotIn('voice_ref', third)

    def test_breeze_retries_an_oom_on_cpu_only_before_any_audio(self):
        self.server.entry = {'id': 'streamtutor-breeze2', 'family': 'breeze_tts',
                             'task': 'tts', 'mode': 'streaming'}
        self.server.mode = 'cuda_oom'
        cpu = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cpu.daemon_threads = True
        cpu.entry, cpu.mode, cpu.requests = self.server.entry, 'ok', []
        cpu.backend = 'cpu'
        cpu.request_started, cpu.first_sent, cpu.release_first, cpu.sent_all = (
            threading.Event() for _ in range(4))
        cpu.events = self.server.events
        thread = threading.Thread(target=cpu.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = replace(self.cfg, model='streamtutor-breeze2', family='breeze_tts', voice='')
            engine = AudioCppEngine(cfg, fallback_url=f'http://127.0.0.1:{cpu.server_port}').for_request()
            engine._server_backend = 'cuda'
            engine._breeze_reference = ('reference-audio', 'Earlier phrase.')
            chunks = list(engine.stream_text([StreamingTextChunk('Next phrase.', flush=True)]))
            self.assertEqual(len(chunks), 2)
            self.assertEqual(engine._server_backend, 'cpu')
            self.assertTrue(engine.buffer_segment_playback)
            self.assertEqual(cpu.requests[0]['options']['reference_text'], 'Earlier phrase.')
            self.assertEqual(cpu.requests[0]['voice_ref']['data'], 'reference-audio')
        finally:
            cpu.shutdown(); cpu.server_close(); thread.join(timeout=2)

    def test_breeze_does_not_repeat_audio_when_cuda_fails_mid_segment(self):
        cfg = replace(self.cfg, model='streamtutor-breeze2', family='breeze_tts', voice='')
        engine = AudioCppEngine(cfg, fallback_url='http://127.0.0.1:12345')
        engine._server_backend = 'cuda'
        self.server.events = [audio_event([1, 2]), {'type': 'error', 'error': {'message': 'CUDA out of memory'}}]
        stream = engine.stream_text([StreamingTextChunk('Do not repeat.', flush=True)])
        self.assertEqual(next(stream)[0].shape, (2, 1))
        with self.assertRaisesRegex(RuntimeError, 'out of memory'):
            next(stream)
        self.assertEqual(engine.cfg.base_url, self.cfg.base_url)

    def test_interrupted_breeze_phrase_is_never_used_as_a_reference(self):
        engine = AudioCppEngine(AudioCppConfig(base_url=self.cfg.base_url, family='breeze_tts'))
        self.server.events = [audio_event([1200] * 24000), {"type": "speech.audio.done"}, "[DONE]"]
        self.server.mode = 'slow_between'
        stream = engine.stream_text([StreamingTextChunk('Interrupted.', flush=True)])
        next(stream)
        stream.close()
        self.assertIsNone(engine._breeze_reference)

    def test_breeze_probe_exercises_two_phrases_and_saves_wav(self):
        from scripts import probe_breeze_continuity as probe
        self.server.entry = {"id": "streamtutor-breeze2", "family": "breeze_tts",
                             "task": "tts", "mode": "streaming"}
        self.server.events = [audio_event([1200] * 24000), {"type": "speech.audio.done"}, "[DONE]"]
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'probe.wav'
            with patch.dict('os.environ', {'AUDIOCPP_BREEZE2_BASE_URL': self.cfg.base_url}), \
                 patch.object(sys, 'argv', ['probe', '--output', str(output)]):
                self.assertEqual(probe.main(), 0)
            with wave.open(str(output), 'rb') as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getnframes()), (24000, 1, 48000))
        self.assertNotIn('voice_ref', self.server.requests[1])
        self.assertIn('voice_ref', self.server.requests[2])

    def test_request_voice_does_not_mutate_cached_engine(self):
        first = self.engine.with_voice("Ryan", "en")
        second = self.engine.with_voice("Vivian", "de")
        list(first.stream_text([StreamingTextChunk("One.", flush=True)]))
        list(second.stream_text([StreamingTextChunk("Two.", flush=True)]))
        self.assertEqual(self.server.requests[0]["voice"], "Ryan")
        self.assertEqual(self.server.requests[0]["options"]["language"], "en")
        self.assertEqual(self.server.requests[1]["voice"], "Vivian")
        self.assertEqual(self.server.requests[1]["options"]["language"], "de")
        self.assertEqual(self.engine.cfg.voice, "af_heart")
        self.assertNotIn("language", self.engine.cfg.options)

    def test_stereo_is_downmixed_using_configured_format(self):
        self.engine = AudioCppEngine(AudioCppConfig(base_url=self.cfg.base_url, channels=2))
        self.server.events = [audio_event([32767, -32768, 16384, 16384]),
                              {"type": "speech.audio.done"}, "[DONE]"]
        chunks = self.collect()
        self.assertEqual(chunks[0][0].shape, (2, 1))
        np.testing.assert_allclose(chunks[0][0][:, 0], [-1 / 65536, .5])

    def test_turn_cancellation_is_isolated_and_interrupts_silent_wait(self):
        first = self.engine.for_request()
        second = self.engine.for_request()
        stop = threading.Event()
        first.set_cancel_event(stop)
        self.server.mode = "slow_between"
        result, errors = [], []

        def run():
            try:
                result.extend(first.stream_text([StreamingTextChunk("Wait.", flush=True)]))
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(self.server.first_sent.wait(3))
        started = time.monotonic()
        stop.set()
        worker.join(1)
        self.assertFalse(worker.is_alive(), "client did not stop while waiting for audio")
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(errors, [])
        self.assertFalse(second._cancelled())
        self.assertLessEqual(len(result), 1)

    def test_cancellation_while_waiting_for_headers(self):
        stop = threading.Event()
        self.engine.set_cancel_event(stop)
        self.server.mode = "slow_headers"
        result, errors = [], []

        def run():
            try:
                result.extend(self.collect())
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(self.server.request_started.wait(3))
        stop.set()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result, [])

    def test_offline_request_is_interruptible_while_waiting(self):
        stop = threading.Event()
        self.engine = AudioCppEngine(AudioCppConfig(base_url=self.cfg.base_url, mode='offline'))
        self.engine.set_cancel_event(stop)
        self.server.mode = 'slow_headers'
        result, errors = [], []

        def run():
            try: result.extend(self.collect())
            except Exception as exc: errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        self.assertTrue(self.server.request_started.wait(3))
        stop.set()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(result, [])

    def test_idle_stream_times_out(self):
        self.server.mode = "slow_between"
        self.engine = AudioCppEngine(AudioCppConfig(base_url=self.cfg.base_url, idle_timeout_s=.15))
        with self.assertRaisesRegex(TimeoutError, "sent no data"):
            self.collect()

    def test_voice_reference_is_uploaded_and_invalid_wav_is_rejected(self):
        with TemporaryDirectory() as tmp:
            reference = Path(tmp) / 'reference.wav'
            with wave.open(str(reference), 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(24000)
                wav.writeframes(np.asarray([0, 100], dtype='<i2').tobytes())
            list(self.engine.stream_text([StreamingTextChunk('Hello.', flush=True)], voice_prompt=reference))
            payload = self.server.requests[-1]
            self.assertNotIn('voice', payload)
            self.assertEqual(base64.b64decode(payload['voice_ref']['data']), reference.read_bytes())
            reference.write_bytes(b'not a wave')
            with self.assertRaisesRegex(ValueError, 'must be a WAV'):
                list(self.engine.stream_text([StreamingTextChunk('Hello.', flush=True)], voice_prompt=reference))

    def test_sync_synthesize_and_save_wav(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.wav"
            audio, rate = self.engine.synthesize("Hello.", save_to=path)
            self.assertEqual(tuple(audio.shape), (1, 5))
            self.assertEqual(rate, 24000)
            with wave.open(str(path), "rb") as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getnframes()), (24000, 1, 5))

    def test_actual_pipeline_emits_audio_before_stream_finishes(self):
        self.server.mode = "slow_between"
        delivery_before_done = []
        events = run_pipeline("stream-input", self.engine, pieces=["Hello."], immediate=True,
                              callback=lambda event, _playback: delivery_before_done.append(
                                  not self.server.sent_all.is_set()) if event["type"] == "audio_chunk" else None)
        self.assertTrue(delivery_before_done[0])
        types = [e["type"] for e in events]
        self.assertLess(types.index("audio_segment_start"), types.index("audio_chunk"))
        self.assertLess(types.index("audio_chunk"), types.index("audio_segment_end"))
        self.assertIn("audio_done", types)


if __name__ == "__main__":
    unittest.main()
