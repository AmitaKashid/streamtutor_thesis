"""Verify non-destructive GPU configuration and explicit per-model routing."""
import copy
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts import prepare_audio_cpp_cuda_multi as prepare
from scripts import probe_audio_cpp_cuda_multi as probe
from scripts import start_tutor_with_cuda_audio as launcher
from tts.audio_cpp_catalog import load_catalog


class MultiConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cpu = {'backend': 'cpu', 'models': []}
        for model, family, mode in [('tts', 'kokoro_tts', 'streaming'),
                                    ('chatterbox', 'chatterbox', 'offline'),
                                    ('voxtral', 'voxtral_tts', 'streaming')]:
            path = self.root / f'{model}.gguf'; path.write_bytes(b'fake')
            entry = {'id': f'streamtutor-{model}', 'family': family, 'task': 'tts',
                     'mode': mode, 'path': str(path)}
            if model == 'chatterbox':
                voice = self.root / 'voice.wav'; voice.write_bytes(b'fake')
                entry['default_voice_preset'] = {'voice_ref': str(voice)}
            self.cpu['models'].append(entry)
        weight = self.root / 'qwen.gguf'; weight.write_bytes(b'fake')
        self.qwen = {'host': '127.0.0.1', 'port': 8098, 'backend': 'cuda', 'threads': 4,
                     'models': [{'id': 'streamtutor-qwen3', 'family': 'qwen3_tts',
                                 'task': 'tts', 'mode': 'streaming', 'path': str(weight),
                                 'session_options': {'qwen3_tts.perf_mode': 'cuda_perf'}}]}

    def tearDown(self): self.tmp.cleanup()

    def test_existing_entries_are_preserved_and_only_one_model_resident(self):
        cpu_before, qwen_before = copy.deepcopy(self.cpu), copy.deepcopy(self.qwen)
        result = prepare.build_multi_config(self.cpu, self.qwen, self.root)
        self.assertEqual(self.cpu, cpu_before); self.assertEqual(self.qwen, qwen_before)
        self.assertEqual((result['backend'], result['port'], result['max_loaded_models']), ('cuda', 8098, 1))
        self.assertTrue(result['lazy_load'])
        entries = {entry['id']: entry for entry in result['models']}
        self.assertEqual(set(entries), {'streamtutor-tts', 'streamtutor-chatterbox',
                                        'streamtutor-voxtral', 'streamtutor-qwen3'})
        self.assertEqual(entries['streamtutor-chatterbox']['default_voice_preset'],
                         self.cpu['models'][1]['default_voice_preset'])
        self.assertEqual(entries['streamtutor-qwen3']['session_options']['qwen3_tts.perf_mode'], 'cuda_perf')

    def test_setup_is_repeatable_and_refuses_to_replace_other_configs(self):
        (self.root / prepare.CPU_NAME).write_text(json.dumps(self.cpu), encoding='utf-8')
        (self.root / prepare.QWEN_NAME).write_text(json.dumps(self.qwen), encoding='utf-8')
        before = {name: (self.root / name).read_bytes() for name in (prepare.CPU_NAME, prepare.QWEN_NAME)}
        target = prepare.prepare(self.root)
        self.assertEqual(prepare.prepare(self.root), target)
        self.assertEqual(before, {name: (self.root / name).read_bytes() for name in before})
        target.write_text('{"owned_by":"someone else"}', encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'was not changed'):
            prepare.prepare(self.root)
        self.assertIn('someone else', target.read_text(encoding='utf-8'))

    def test_missing_reference_is_rejected(self):
        Path(self.cpu['models'][1]['default_voice_preset']['voice_ref']).unlink()
        with self.assertRaisesRegex(ValueError, 'reference WAV not found'):
            prepare.build_multi_config(self.cpu, self.qwen, self.root)


class MultiRouteTests(unittest.TestCase):
    def test_only_selected_models_and_qwen_use_gpu(self):
        with patch.dict(os.environ, {'AUDIOCPP_VOXTRAL_BASE_URL': 'http://old'}, clear=True):
            selected = launcher.configure_routes(['kokoro', 'chatterbox'])
            self.assertEqual(selected, ('kokoro', 'chatterbox', 'chatterbox_stream', 'qwen3'))
            self.assertEqual(os.environ['AUDIOCPP_BASE_URL'], launcher.CPU_URL)
            self.assertEqual(os.environ['AUDIOCPP_QWEN3_BASE_URL'], launcher.GPU_URL)
            self.assertNotIn('AUDIOCPP_VOXTRAL_BASE_URL', os.environ)
            self.assertEqual(os.environ['AUDIOCPP_CHATTERBOX_STREAM_BASE_URL'], launcher.GPU_URL)
            self.assertEqual(os.environ['AUDIOCPP_CAPTIONS'], 'acoustic')

    def test_preflight_refuses_non_cuda_server(self):
        engine = types.SimpleNamespace(cfg=types.SimpleNamespace(base_url=launcher.GPU_URL, model='test'),
                                       load=lambda: None, _server_backend='cpu', buffer_segment_playback=False)
        with self.assertRaisesRegex(RuntimeError, 'did not use CUDA'):
            launcher.check_routes(('qwen3',), lambda _: engine)


class MultiProbeTests(unittest.TestCase):
    def test_conservative_headroom_uses_file_size_and_reserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'weights'; path.write_bytes(b'x' * (2 * 1024 * 1024))
            self.assertEqual(probe.can_try_model(path, 257, 256), (False, 2))
            self.assertEqual(probe.can_try_model(path, 258, 256), (True, 2))

    def test_checks_only_expected_cuda_server_and_restores_qwen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = load_catalog()
            data = []
            for name in (*probe.OPTIONS, 'qwen3'):
                spec = catalog[name]; path = root / f'{name}.gguf'; path.write_bytes(b'x')
                data.append({'id': spec.server_model, 'task': spec.task, 'mode': spec.mode,
                             'family': spec.family, 'path': str(path)})
            actions = []
            def handle(request):
                actions.append((request.method, request.url.path))
                if request.url.path == '/health': return httpx.Response(200, json={'status': 'ok', 'backend': 'cuda'})
                if request.url.path == '/v1/models': return httpx.Response(200, json={'data': data})
                if request.url.path == '/v1/tasks/unload_all_models': return httpx.Response(200, json={'unloaded': []})
                return httpx.Response(404)
            client = httpx.Client(transport=httpx.MockTransport(handle))
            with patch.object(probe.httpx, 'Client', return_value=client), \
                 patch.object(probe, 'gpu_free_mib', return_value=512), \
                 patch.object(probe, 'run_probe', return_value=0) as run:
                self.assertEqual(probe.main(['--models', 'kokoro']), 0)
            self.assertEqual([call.args[0] for call in run.call_args_list], ['kokoro', 'qwen3'])
            self.assertIn(('POST', '/v1/tasks/unload_all_models'), actions)

    def test_low_memory_skips_model_without_calling_its_synthesizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); catalog = load_catalog(); data = []
            for name in (*probe.OPTIONS, 'qwen3'):
                spec = catalog[name]; path = root / f'{name}.gguf'; path.write_bytes(b'x')
                data.append({'id': spec.server_model, 'task': spec.task, 'mode': spec.mode,
                             'family': spec.family, 'path': str(path)})
            def handle(request):
                if request.url.path == '/health': return httpx.Response(200, json={'status': 'ok', 'backend': 'cuda'})
                if request.url.path == '/v1/models': return httpx.Response(200, json={'data': data})
                if request.url.path == '/v1/tasks/unload_all_models': return httpx.Response(200, json={'unloaded': []})
                return httpx.Response(404)
            client = httpx.Client(transport=httpx.MockTransport(handle))
            with patch.object(probe.httpx, 'Client', return_value=client), \
                 patch.object(probe, 'gpu_free_mib', return_value=256), \
                 patch.object(probe, 'run_probe', return_value=0) as run:
                self.assertEqual(probe.main(['--models', 'voxtral']), 0)
            self.assertEqual([call.args[0] for call in run.call_args_list], ['qwen3'])

    def test_unknown_server_is_not_unloaded(self):
        def handle(request):
            if request.url.path == '/health': return httpx.Response(200, json={'status': 'ok', 'backend': 'cuda'})
            if request.url.path == '/v1/models': return httpx.Response(200, json={'data': [{'id': 'unrelated', 'task': 'tts'}]})
            raise AssertionError('unload should not be called')
        client = httpx.Client(transport=httpx.MockTransport(handle))
        with patch.object(probe.httpx, 'Client', return_value=client):
            self.assertEqual(probe.main(['--models', 'kokoro']), 1)

    def test_qwen_is_rewarmed_if_the_memory_check_fails_after_unloading(self):
        catalog = load_catalog()
        data = [{'id': catalog[name].server_model, 'task': catalog[name].task,
                 'mode': catalog[name].mode, 'family': catalog[name].family}
                for name in (*probe.OPTIONS, 'qwen3')]
        def handle(request):
            if request.url.path == '/health': return httpx.Response(200, json={'status': 'ok', 'backend': 'cuda'})
            if request.url.path == '/v1/models': return httpx.Response(200, json={'data': data})
            if request.url.path == '/v1/tasks/unload_all_models': return httpx.Response(200, json={'unloaded': []})
            return httpx.Response(404)
        client = httpx.Client(transport=httpx.MockTransport(handle))
        with patch.object(probe.httpx, 'Client', return_value=client), \
             patch.object(probe, 'gpu_free_mib', side_effect=OSError('nvidia-smi failed')), \
             patch.object(probe, 'run_probe', return_value=0) as run:
            self.assertEqual(probe.main(['--models', 'kokoro']), 1)
        self.assertEqual([call.args[0] for call in run.call_args_list], ['qwen3'])


if __name__ == '__main__': unittest.main()
