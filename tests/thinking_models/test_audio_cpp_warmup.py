"""Exercise preparation ordering, priority and the real audio.cpp adapter."""
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from tts.audio_cpp_engine import AudioCppConfig, AudioCppEngine, _server_lock
from tts.audio_cpp_warmup import AudioCppWarmup
from tts.audio_cpp_factory import build_audio_cpp_engine
from tts.base_engine import StreamingTextChunk
import test_audio_cpp_engine as engine_tests


class FakeEngine:
    def __init__(self, base_url, calls, *, started=None, cancelled=None):
        self.cfg = AudioCppConfig(base_url=base_url)
        self.calls = calls
        self.started = started
        self.cancelled = cancelled
        self.event = None

    def with_voice(self, voice, language):
        self.calls.append(("voice", voice, language))
        return self

    def set_cancel_event(self, event):
        self.event = event

    def load(self):
        self.calls.append(("load", self.cfg.model))

    def stream_text(self, chunks):
        self.calls.append(("speech", [chunk.text for chunk in chunks], self.cfg.busy_wait_s))
        if self.started:
            self.started.set()
        if self.cancelled:
            self.event.wait(2)
            if self.event.is_set():
                self.cancelled.set()
                return
        yield np.zeros((1, 1), dtype=np.float32), 24000


class WarmupTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.events = []
        self.finished = threading.Event()
        self.manager = AudioCppWarmup(
            lambda model: FakeEngine("http://127.0.0.1:19876", self.calls), debounce_s=.03)

    def tearDown(self):
        self.manager.close()
        if self.manager._thread:
            self.manager._thread.join(timeout=3)

    def callback(self, name):
        def result(status):
            self.events.append((name, status))
            if status in {"ready", "failed"}:
                self.finished.set()
        return result

    def test_prepares_only_latest_selection_and_qwen_voice(self):
        self.manager.schedule("owner", "kokoro", "", "", self.callback("kokoro"))
        self.manager.schedule("owner", "qwen3", "Vivian", "en", self.callback("qwen3"))
        self.assertTrue(self.finished.wait(2))
        self.assertEqual(self.calls[0], ("voice", "Vivian", "en"))
        self.assertEqual(sum(call[0] == "speech" for call in self.calls), 1)
        self.assertIn(("qwen3", "ready"), self.events)
        self.assertNotIn(("kokoro", "ready"), self.events)

    def test_ready_state_is_scoped_and_invalidated_by_a_real_turn(self):
        self.manager.schedule('owner', 'breeze2', '', '', self.callback('breeze2'))
        self.assertTrue(self.finished.wait(2))
        self.assertTrue(self.manager.is_ready('owner', 'breeze2'))
        self.assertFalse(self.manager.is_ready('other', 'breeze2'))
        self.manager.begin_turn()
        self.assertFalse(self.manager.is_ready('owner', 'breeze2'))
        self.manager.end_turn()

    def test_real_turn_cancels_pending_preparation(self):
        self.manager.schedule("owner", "kokoro", "", "", self.callback("kokoro"))
        self.manager.begin_turn()
        time.sleep(.1)
        self.assertEqual(self.calls, [])
        self.assertIn(("kokoro", "deferred"), self.events)
        self.manager.end_turn()

    def test_new_selection_waits_until_active_turn_finishes(self):
        self.manager.begin_turn()
        self.manager.schedule("owner", "kokoro", "", "", self.callback("kokoro"))
        time.sleep(.1)
        self.assertEqual(self.calls, [])
        self.manager.end_turn()
        self.assertTrue(self.finished.wait(2))
        self.assertEqual(sum(call[0] == "speech" for call in self.calls), 1)

    def test_active_preparation_is_cooperatively_cancelled(self):
        started, cancelled = threading.Event(), threading.Event()
        self.manager.factory = lambda model: FakeEngine("http://127.0.0.1:19876", self.calls,
                                                        started=started, cancelled=cancelled)
        self.manager.schedule("owner", "kokoro", "", "", self.callback("kokoro"))
        self.assertTrue(started.wait(2))
        self.manager.begin_turn()
        self.assertTrue(cancelled.wait(1))
        self.assertIn(("kokoro", "deferred"), self.events)
        self.assertNotIn(("kokoro", "ready"), self.events)
        self.manager.end_turn()

    def test_busy_server_is_never_waited_on_by_preparation(self):
        lock = _server_lock("http://127.0.0.1:19876")
        status = threading.Event()
        with lock:
            self.manager.schedule("owner", "kokoro", "", "", lambda s: status.set() if s == "deferred" else None)
            self.assertTrue(status.wait(1))
        self.assertFalse(any(call[0] == "speech" for call in self.calls))

    def test_old_session_disconnect_does_not_cancel_newer_selection(self):
        started, cancelled = threading.Event(), threading.Event()
        def factory(model):
            return FakeEngine("http://127.0.0.1:19876", self.calls,
                              started=started if model == "kokoro" else None,
                              cancelled=cancelled if model == "kokoro" else None)
        self.manager.factory = factory
        self.manager.schedule("old", "kokoro", "", "", self.callback("old"))
        self.assertTrue(started.wait(2))
        self.manager.schedule("new", "qwen3", "Vivian", "en", self.callback("new"))
        self.manager.cancel_owner("old")
        self.assertTrue(self.finished.wait(2))
        self.assertIn(("new", "ready"), self.events)

    def test_custom_resource_preparation_runs_before_background_synthesis(self):
        order, done = [], threading.Event()
        def factory(cancelled):
            self.assertFalse(cancelled.is_set())
            order.append('resources')
            return FakeEngine('http://127.0.0.1:19876', self.calls)
        self.manager.schedule('owner', 'breeze2', '', '',
                              lambda status: done.set() if status == 'ready' else None,
                              prepare_engine=factory, on_finish=lambda status: order.append(status))
        self.assertTrue(done.wait(2))
        self.assertEqual(order, ['resources', 'ready'])
        self.assertTrue(any(call[0] == 'speech' for call in self.calls))

    def test_user_turn_cancels_running_resource_preparation(self):
        started, finished = threading.Event(), threading.Event()
        statuses = []
        def factory(cancelled):
            started.set()
            cancelled.wait(2)
            return None
        self.manager.schedule('owner', 'breeze2', '', '', lambda _status: None,
                              prepare_engine=factory,
                              on_finish=lambda status: (statuses.append(status), finished.set()))
        self.assertTrue(started.wait(2))
        self.assertTrue(self.manager.is_preparing('owner', 'breeze2'))
        self.manager.begin_turn()
        self.assertTrue(finished.wait(2))
        self.assertEqual(statuses, ['deferred'])
        self.assertFalse(any(call[0] == 'speech' for call in self.calls))
        self.manager.end_turn()

    def test_real_breeze_turn_adopts_gpu_while_warmup_holds_the_server(self):
        from test_breeze_gpu_sharing import FakeHost
        from tts.gpu_speech_resources import SpeechResources, CUDA_URL
        host = FakeHost()
        resources = SpeechResources(host, _server_lock(CUDA_URL))
        resources.register('owner', lambda: False)
        started, cancelled = threading.Event(), threading.Event()
        def preflight(event):
            if not resources.prepare_breeze('owner', 'faster-whisper', 'token', event):
                return None
            return FakeEngine(CUDA_URL, self.calls, started=started, cancelled=cancelled)
        self.manager.schedule('owner', 'breeze2', '', '', lambda _status: None,
                              prepare_engine=preflight,
                              on_finish=lambda status: resources.cancel_preparation('owner', 'token')
                              if status != 'ready' else None)
        self.assertTrue(started.wait(2))
        # This is the same transition as apply_config: it must not fall back
        # to CPU merely because the warmup owns the server admission lock.
        self.assertEqual(resources.select('owner', 'faster-whisper', 'breeze2'), CUDA_URL)
        self.manager.begin_turn()
        self.assertTrue(cancelled.wait(1))
        self.assertTrue(resources._sessions['owner'][2])
        self.manager.end_turn()


class WarmupHttpTest(unittest.TestCase):
    def setUp(self):
        self.fixture = engine_tests.AudioCppEngineTest("test_registration_stream_format_and_pcm")
        self.fixture.setUp()
        self.server = self.fixture.server
        self.cfg = self.fixture.cfg

    def tearDown(self):
        self.fixture.tearDown()

    def test_real_http_adapter_prepares_selected_model_without_emitting_to_browser(self):
        self.server.entry = {"id": "streamtutor-tts", "family": "kokoro_tts", "task": "tts", "mode": "streaming"}
        ready = threading.Event()
        statuses = []
        manager = AudioCppWarmup(build_audio_cpp_engine, debounce_s=.01)
        try:
            with patch.dict("os.environ", {"AUDIOCPP_BASE_URL": self.cfg.base_url}):
                def result(status):
                    statuses.append(status)
                    if status in {"ready", "failed"}: ready.set()
                manager.schedule("test", "kokoro", "", "", result)
                self.assertTrue(ready.wait(3))
            self.assertEqual(statuses[-1], "ready")
            self.assertEqual(len(self.server.requests), 1)
            self.assertEqual(self.server.requests[0]["input"], "Hello there.")
            self.assertEqual(self.server.requests[0]["model"], "streamtutor-tts")
        finally:
            manager.close()
            if manager._thread: manager._thread.join(timeout=2)

    def test_user_turn_interrupts_warmup_and_releases_local_admission(self):
        self.server.entry = {"id": "streamtutor-tts", "family": "kokoro_tts", "task": "tts", "mode": "streaming"}
        self.server.mode = "slow_headers"
        manager = AudioCppWarmup(build_audio_cpp_engine, debounce_s=.01)
        try:
            with patch.dict("os.environ", {"AUDIOCPP_BASE_URL": self.cfg.base_url}):
                manager.schedule("test", "kokoro", "", "", lambda _status: None)
                self.assertTrue(self.server.request_started.wait(2))
                time.sleep(.1)  # let the first test handler enter its slow response
                manager.begin_turn()
                self.server.mode = "ok"
                engine = AudioCppEngine(self.cfg)
                started = time.monotonic()
                audio = list(engine.stream_text([StreamingTextChunk("Actual answer.", flush=True)]))
                self.assertLess(time.monotonic() - started, 1.0)
                self.assertEqual(len(audio), 2)
                self.assertEqual(self.server.requests[-1]["input"], "Actual answer.")
                manager.end_turn()
        finally:
            manager.close()
            if manager._thread: manager._thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
