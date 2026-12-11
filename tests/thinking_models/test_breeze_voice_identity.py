"""The synthetic Breeze identity survives turns and interrupted preparation."""
import base64
import io
import json
import threading
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tts.audio_cpp_engine import AudioCppEngine
from tts.audio_cpp_warmup import AudioCppWarmup
from tts.base_engine import StreamingTextChunk
from tts.breeze_voice import BreezeVoiceStore, REFERENCE_TEXT
import test_audio_cpp_engine as engine_tests


def wav_bytes():
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(np.full(24000, 1200, dtype="<i2").tobytes())
    return out.getvalue()


class BreezeVoiceStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "voices" / "reference.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_persists_only_fixed_synthetic_reference_across_store_instances(self):
        first = BreezeVoiceStore(self.path).get_or_create(wav_bytes, lambda: False)
        def unexpected():
            self.fail("an existing identity must not be regenerated")
        second = BreezeVoiceStore(self.path).get_or_create(unexpected, lambda: False)
        self.assertEqual(first, second)
        doc = json.loads(self.path.read_text())
        self.assertEqual(doc["text"], REFERENCE_TEXT)
        self.assertEqual(base64.b64decode(doc["audio_base64"]), wav_bytes())

    def test_interrupted_or_invalid_audio_is_never_saved(self):
        stop = threading.Event()
        def interrupted():
            stop.set()
            return wav_bytes()
        self.assertIsNone(BreezeVoiceStore(self.path).get_or_create(interrupted, stop.is_set))
        self.assertFalse(self.path.exists())
        with self.assertRaises(ValueError):
            BreezeVoiceStore(self.path).get_or_create(lambda: b"not audio", lambda: False)
        self.assertFalse(self.path.exists())

    def test_corrupt_reference_is_reported_without_replacement(self):
        self.path.parent.mkdir()
        self.path.write_text('{"broken": true}')
        with self.assertRaisesRegex(RuntimeError, "Move the file aside"):
            BreezeVoiceStore(self.path).get_or_create(wav_bytes, lambda: False)
        self.assertEqual(self.path.read_text(), '{"broken": true}')

    def test_simultaneous_requests_create_once_without_holding_condition(self):
        store = BreezeVoiceStore(self.path)
        started, release = threading.Event(), threading.Event()
        calls, results = [], []
        def builder():
            calls.append(1)
            started.set()
            self.assertTrue(release.wait(2))
            return wav_bytes()
        def run():
            results.append(store.get_or_create(builder, lambda: False))
        one = threading.Thread(target=run)
        two = threading.Thread(target=run)
        one.start()
        self.assertTrue(started.wait(1))
        two.start()
        release.set()
        one.join(3)
        two.join(3)
        self.assertFalse(one.is_alive() or two.is_alive())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], results[1])

    def test_two_process_stores_keep_first_published_voice(self):
        first_store, second_store = BreezeVoiceStore(self.path), BreezeVoiceStore(self.path)
        barrier = threading.Barrier(2)
        results = []
        def run(store, marker):
            def builder():
                barrier.wait(timeout=2)
                data = bytearray(wav_bytes())
                data[-2:] = marker.to_bytes(2, "little")
                return bytes(data)
            results.append(store.get_or_create(builder, lambda: False))
        threads = [threading.Thread(target=run, args=(first_store, 1000)),
                   threading.Thread(target=run, args=(second_store, 2000))]
        for thread in threads: thread.start()
        for thread in threads: thread.join(3)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], results[1])


class BreezeVoiceHttpTest(unittest.TestCase):
    def setUp(self):
        self.fixture = engine_tests.AudioCppEngineTest("test_registration_stream_format_and_pcm")
        self.fixture.setUp()
        self.server = self.fixture.server
        self.server.entry = {"id": "streamtutor-breeze2", "family": "breeze_tts", "task": "tts", "mode": "streaming"}
        self.server.events = [engine_tests.audio_event([1200] * 24000), {"type": "speech.audio.done"}, "[DONE]"]
        self.cfg = replace(self.fixture.cfg, model="streamtutor-breeze2", family="breeze_tts", voice="")
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "reference.json"

    def tearDown(self):
        self.fixture.tearDown()
        self.tmp.cleanup()

    def engine(self, store):
        engine = AudioCppEngine(self.cfg)
        engine.use_breeze_voice_store(store)
        return engine

    def test_independent_answers_and_restart_use_same_reference(self):
        store = BreezeVoiceStore(self.path)
        engine = self.engine(store)
        for text in ("Private first answer.", "A different answer."):
            list(engine.for_request().stream_text([StreamingTextChunk(text, flush=True)]))
        restarted = self.engine(BreezeVoiceStore(self.path))
        list(restarted.for_request().stream_text([StreamingTextChunk("After restart.", flush=True)]))
        bootstrap, *answers = self.server.requests
        self.assertEqual(bootstrap["input"], REFERENCE_TEXT)
        self.assertNotIn("voice_ref", bootstrap)
        self.assertEqual(len(answers), 3)
        refs = [request["voice_ref"]["data"] for request in answers]
        self.assertEqual(len(set(refs)), 1)
        self.assertTrue(all(request["options"]["reference_text"] == REFERENCE_TEXT for request in answers))
        self.assertNotIn("Private", self.path.read_text())

    def test_warmup_creates_reference_before_real_turn_and_does_not_deadlock(self):
        store = BreezeVoiceStore(self.path)
        ready = threading.Event()
        manager = AudioCppWarmup(lambda _model: self.engine(store), debounce_s=0)
        try:
            manager.schedule("owner", "breeze2", "", "", lambda status: ready.set() if status == "ready" else None)
            self.assertTrue(ready.wait(5))
            list(self.engine(store).for_request().stream_text([StreamingTextChunk("User answer.", flush=True)]))
            self.assertEqual([request["input"] for request in self.server.requests],
                             [REFERENCE_TEXT, "Hello there.", "User answer."])
            self.assertEqual(self.server.requests[1]["voice_ref"], self.server.requests[2]["voice_ref"])
        finally:
            manager.close()
            if manager._thread: manager._thread.join(3)

    def test_interrupted_bootstrap_cannot_deadlock_or_save_partial_reference(self):
        store = BreezeVoiceStore(self.path)
        self.server.mode = "hold_first"
        manager = AudioCppWarmup(lambda _model: self.engine(store), debounce_s=0)
        errors = []
        try:
            manager.schedule("owner", "breeze2", "", "", lambda _status: None)
            self.assertTrue(self.server.request_started.wait(3))
            manager.begin_turn()
            self.server.mode = "ok"
            self.server.release_first.set()
            def answer():
                try:
                    list(self.engine(store).for_request().stream_text(
                        [StreamingTextChunk("An actual answer.", flush=True)]))
                except Exception as exc:
                    errors.append(exc)
            thread = threading.Thread(target=answer)
            thread.start()
            thread.join(6)
            self.assertFalse(thread.is_alive(), "real turn must not deadlock behind warmup")
            self.assertEqual(errors, [])
            self.assertEqual(self.server.requests[-1]["input"], "An actual answer.")
            self.assertIn("voice_ref", self.server.requests[-1])
            self.assertEqual(json.loads(self.path.read_text())["text"], REFERENCE_TEXT)
            manager.end_turn()
        finally:
            self.server.release_first.set()
            manager.close()
            if manager._thread: manager._thread.join(3)

    def test_busy_server_defers_voice_preparation(self):
        self.server.mode = "always_busy"
        done = threading.Event()
        statuses = []
        manager = AudioCppWarmup(lambda _model: self.engine(BreezeVoiceStore(self.path)), debounce_s=0)
        try:
            manager.schedule("owner", "breeze2", "", "", lambda status: None,
                             on_finish=lambda status: (statuses.append(status), done.set()))
            self.assertTrue(done.wait(3))
            self.assertEqual(statuses, ["deferred"])
            self.assertFalse(self.path.exists())
        finally:
            manager.close()
            if manager._thread: manager._thread.join(3)


if __name__ == "__main__":
    unittest.main()
