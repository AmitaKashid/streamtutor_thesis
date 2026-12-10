import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts import prepare_audio_cpp_cuda_multi as config
from scripts import start_streamtutor_fast as launcher
from tts.gpu_speech_resources import SpeechResources, WindowsSpeechHost, CUDA_URL, CPU_URL


class FakeHost:
    def __init__(self):
        self.listeners = {8095: {'pid': 1}, 8096: {'pid': 2}}
        self.ready = set(self.listeners)
        self.loaded = 'streamtutor-qwen3'
        self.free = 4800
        self.actions = []
        self.failure = None

    def verify_server(self): self.actions.append('verify')
    def pause_candidates(self):
        if self.failure == 'active': raise RuntimeError('active client')
        return dict(self.listeners)
    def pause(self, port, row):
        self.actions.append(('pause', port))
        if self.failure == port: raise RuntimeError('pause failed')
        self.listeners.pop(port)
        self.ready.discard(port)
    def models(self): return [{'id': self.loaded, 'loaded': True}] if self.loaded else []
    def is_ready(self, port): return port in self.ready
    def unload(self): self.actions.append('unload'); self.loaded = None
    def free_mib(self): return self.free
    def required_mib(self): return 4644
    def ensure_service(self, port):
        self.actions.append(('start', port))
        self.ready.add(port)
        self.listeners[port] = {'pid': port}


class SharingTests(unittest.TestCase):
    def setUp(self):
        self.host = FakeHost()
        self.busy = False
        self.server = threading.RLock()
        self.manager = SpeechResources(self.host, self.server)
        self.manager.register('one', lambda: self.busy)

    def test_breeze_pauses_idle_stt_unloads_other_voice_and_routes_cuda(self):
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CUDA_URL)
        self.assertEqual(self.host.ready, set())
        self.assertIn('unload', self.host.actions)
        prior = list(self.host.actions)
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CUDA_URL)
        self.assertEqual(self.host.actions, prior)  # No process polling on every question.

    def test_memory_failure_restores_both_services_and_uses_cpu(self):
        self.host.free = 2000
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CPU_URL)
        self.assertEqual(self.host.ready, {8095, 8096})

    def test_logged_4565_mib_is_eligible_for_the_new_768_mib_reserve(self):
        self.host.free = 4565
        self.host.required_mib = lambda: 3620 + 768
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CUDA_URL)

    def test_reserve_is_still_enforced(self):
        self.host.free = 4387
        self.host.required_mib = lambda: 3620 + 768
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CPU_URL)
        self.assertEqual(self.host.ready, {8095, 8096})

    def test_partial_pause_failure_restores_only_journalled_services(self):
        self.host.failure = 8096
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CPU_URL)
        self.assertEqual(self.host.ready, {8095, 8096})
        self.assertEqual(self.manager._paused, set())

    def test_external_active_connection_prevents_any_pause_or_unload(self):
        self.host.failure = 'active'
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CPU_URL)
        self.assertNotIn('unload', self.host.actions)
        self.assertFalse(any(isinstance(x, tuple) and x[0] == 'pause' for x in self.host.actions))

    def test_selecting_stt_unloads_breeze_and_starts_selected_service(self):
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CUDA_URL)
        self.host.loaded = 'streamtutor-breeze2'
        self.assertEqual(self.manager.select('one', 'mega-asr', 'breeze2'), CPU_URL)
        self.assertIsNone(self.host.loaded)
        self.assertIn(8095, self.host.ready)
        self.assertNotIn(8096, self.host.ready)  # Not needed yet.
        self.manager.select('one', 'parakeet', 'kokoro')
        self.assertIn(8096, self.host.ready)

    def test_other_session_using_stt_prevents_pause(self):
        self.manager.register('two', lambda: False)
        self.manager.select('two', 'parakeet', 'qwen3')
        self.host.actions.clear()
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CPU_URL)
        self.assertNotIn('unload', self.host.actions)
        self.assertIn(8096, self.host.ready)

    def test_other_session_using_breeze_prevents_stt_start(self):
        self.manager.select('one', 'faster-whisper', 'breeze2')
        self.manager.register('two', lambda: False)
        with self.assertRaisesRegex(RuntimeError, 'Another tutor session'):
            self.manager.select('two', 'mega-asr', 'qwen3')
        self.assertNotIn(8095, self.host.ready)

    def test_switch_while_busy_fails_without_stopping_or_unloading(self):
        self.manager.select('one', 'mega-asr', 'qwen3')
        self.host.actions.clear()
        self.busy = True
        with self.assertRaisesRegex(RuntimeError, 'Finish or interrupt'):
            self.manager.select('one', 'faster-whisper', 'breeze2')
        self.assertEqual(self.host.actions, [])

    def test_other_active_turn_prevents_eviction_between_segments(self):
        self.manager.register('two', lambda: True)
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CPU_URL)
        self.assertNotIn('unload', self.host.actions)

    def test_second_question_keeps_inflight_breeze_gpu_claim(self):
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CUDA_URL)
        self.busy = True
        self.manager.register('two', lambda: True)
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CUDA_URL)
        self.assertTrue(self.manager._sessions['one'][2])

    def test_running_warmup_blocks_transcription_start_even_before_breeze_is_loaded(self):
        locked = threading.Event()
        release = threading.Event()
        def reserve_server():
            with self.server:
                locked.set()
                release.wait(timeout=2)
        thread = threading.Thread(target=reserve_server)
        thread.start()
        self.assertTrue(locked.wait(timeout=1))
        self.host.actions.clear()
        try:
            with self.assertRaisesRegex(RuntimeError, 'speech server is busy'):
                self.manager.select('one', 'mega-asr', 'qwen3')
            self.assertNotIn(('start', 8095), self.host.actions)
            self.assertNotIn('unload', self.host.actions)
        finally:
            release.set()
            thread.join(timeout=2)

    def test_unrecognized_cuda_process_does_not_pause_or_unload(self):
        self.host.verify_server = mock.Mock(side_effect=RuntimeError('unexpected process'))
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CPU_URL)
        self.assertEqual(self.host.ready, {8095, 8096})
        self.assertNotIn('unload', self.host.actions)

    def test_shutdown_releases_breeze_before_restoring_paused_services(self):
        self.manager.select('one', 'faster-whisper', 'breeze2')
        self.host.loaded = 'streamtutor-breeze2'
        self.host.actions.clear()
        self.manager.close()
        self.assertLess(self.host.actions.index('unload'), self.host.actions.index(('start', 8095)))
        self.assertEqual(self.host.ready, {8095, 8096})

    def test_prepared_selection_is_adopted_by_real_turn_while_server_is_busy(self):
        cancelled = threading.Event()
        self.assertTrue(self.manager.prepare_breeze('one', 'faster-whisper', 'warm', cancelled))
        locked, release = threading.Event(), threading.Event()
        def reserve_server():
            with self.server:
                locked.set()
                release.wait(timeout=2)
        worker = threading.Thread(target=reserve_server)
        worker.start()
        self.assertTrue(locked.wait(timeout=1))
        try:
            self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CUDA_URL)
            self.manager.cancel_preparation('one', 'warm')
            self.assertTrue(self.manager._sessions['one'][2])
        finally:
            release.set()
            worker.join(timeout=2)

    def test_cancelled_preparation_restores_previous_session_claim(self):
        self.manager.select('one', 'faster-whisper', 'qwen3')
        self.assertTrue(self.manager.prepare_breeze('one', 'faster-whisper', 'warm', threading.Event()))
        self.manager.cancel_preparation('one', 'old-token')
        self.assertTrue(self.manager._sessions['one'][2])
        self.manager.cancel_preparation('one', 'warm')
        self.assertEqual(self.manager._sessions['one'][:3], ('faster-whisper', 'qwen3', False))

    def test_failed_preparation_cools_down_gpu_but_stale_failure_does_not(self):
        self.assertTrue(self.manager.prepare_breeze('one', 'faster-whisper', 'warm', threading.Event()))
        self.manager.fail_preparation('one', 'old-token')
        self.assertEqual(self.manager._breeze_failed_until, 0)
        self.manager.fail_preparation('one', 'warm')
        self.assertGreater(self.manager._breeze_failed_until, 0)
        self.assertEqual(self.manager.select('one', 'faster-whisper', 'breeze2'), CPU_URL)

    def test_transiently_busy_session_defers_warmup(self):
        self.busy = True
        self.assertIsNone(self.manager.prepare_breeze('one', 'faster-whisper', 'warm', threading.Event()))
        self.assertEqual(self.host.ready, {8095, 8096})


class ConfigTests(unittest.TestCase):
    def test_breeze_extends_config_without_changing_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            for mid, family, mode in [('tts', 'kokoro_tts', 'streaming'),
                                      ('chatterbox', 'chatterbox', 'offline'),
                                      ('voxtral', 'voxtral_tts', 'streaming'),
                                      ('qwen3', 'qwen3_tts', 'streaming'),
                                      ('breeze2', 'breeze_tts', 'streaming')]:
                path = root / (mid + '.gguf'); path.touch()
                entry = {'id': 'streamtutor-' + mid, 'family': family, 'task': 'tts',
                         'mode': mode, 'path': str(path)}
                if mid == 'chatterbox':
                    voice = root / 'voice.wav'; voice.touch()
                    entry['default_voice_preset'] = {'voice_ref': str(voice)}
                entries.append(entry)
            cpu = {'models': entries[:3]}
            qwen = {'host': '127.0.0.1', 'port': 8098, 'backend': 'cuda', 'models': [entries[3]]}
            breeze = {'models': [entries[4]]}
            for name, value in [(config.CPU_NAME, cpu), (config.QWEN_NAME, qwen), (config.BREEZE_NAME, breeze)]:
                (root / name).write_text(json.dumps(value))
            target = config.prepare(root)
            self.assertEqual(target.name, config.BREEZE_MULTI_NAME)
            self.assertEqual(config.prepare(root), target)
            result = json.loads(target.read_text())
            self.assertEqual(len(result['models']), 5)
            self.assertEqual(result['models'][-1]['id'], 'streamtutor-breeze2')
            self.assertEqual(result['max_loaded_models'], 1)
            self.assertEqual(json.loads((root / config.CPU_NAME).read_text()), cpu)
            self.assertTrue((root / config.MULTI_NAME).is_file())
            # A conflicting custom five-model config is left untouched, and
            # the already prepared four-model server remains usable.
            target.write_text('{"custom": true}')
            self.assertEqual(config.prepare(root).name, config.MULTI_NAME)
            self.assertEqual(json.loads(target.read_text()), {'custom': True})

    def test_launcher_accepts_breeze_only_with_matching_spec(self):
        entries = [{'id': mid, 'family': spec[0], 'task': spec[1], 'mode': spec[2]}
                   for mid, spec in launcher.MODEL_SPECS.items()]
        entries.append({'id': launcher.BREEZE_ID, 'family': 'breeze_tts', 'task': 'tts', 'mode': 'streaming'})
        with mock.patch.object(launcher, 'local_json', side_effect=[{'status': 'ok', 'backend': 'cuda'}, {'data': entries}]):
            self.assertIn(launcher.BREEZE_ID, launcher.inspect_cuda_server())
        entries[-1]['family'] = 'wrong'
        with mock.patch.object(launcher, 'local_json', side_effect=[{'status': 'ok', 'backend': 'cuda'}, {'data': entries}]):
            with self.assertRaisesRegex(RuntimeError, 'incompatible'):
                launcher.inspect_cuda_server()


class WindowsHostInspectionTests(unittest.TestCase):
    def test_only_the_expected_server_process_and_one_model_config_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            host = WindowsSpeechHost(root, root)
            config_path = root / 'server-cuda-multi-breeze2.json'
            config_path.write_text(json.dumps({'host': '127.0.0.1', 'backend': 'cuda', 'port': 8098,
                                               'max_loaded_models': 1, 'lazy_load': True}))
            exe = root / 'bin-cuda12.4-v0.9.7' / 'audiocpp_server.exe'
            row = {'name': 'audiocpp_server.exe', 'executable': str(exe),
                   'command': f'"{exe}" --config "{config_path}" --no-ui'}
            with mock.patch('tts.gpu_speech_resources.subprocess.run',
                            return_value=SimpleNamespace(stdout=json.dumps(row))) as run:
                host.verify_server()
                row['command'] += ' --other'
                run.return_value.stdout = json.dumps(row)
                with self.assertRaisesRegex(RuntimeError, 'nothing was stopped'):
                    host.verify_server()

    def test_failed_connection_inspection_does_not_assume_services_are_idle(self):
        host = WindowsSpeechHost(Path('.'), Path('.'))
        with mock.patch('tts.gpu_speech_resources.subprocess.run',
                        side_effect=RuntimeError('connection query failed')):
            with self.assertRaisesRegex(RuntimeError, 'connection query failed'):
                host._connections([8095])


if __name__ == '__main__': unittest.main()
