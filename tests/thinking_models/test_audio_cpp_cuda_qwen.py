"""CUDA setup and per-model routing without a GPU or a network download."""
import copy
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts import setup_audio_cpp_cuda_qwen as setup
from tts.audio_cpp_catalog import load_catalog
from tts.audio_cpp_discovery import speech_model_choices
from tts.audio_cpp_routes import audio_cpp_base_url


class CudaSetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.weight = self.root / 'qwen.gguf'
        self.weight.write_bytes(b'test weight')
        self.original = {'backend': 'cpu', 'port': 8097, 'models': [
            {'id': 'streamtutor-qwen3', 'family': 'qwen3_tts', 'task': 'tts',
             'mode': 'streaming', 'path': str(self.weight)}]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_test_server_config_uses_existing_weights_without_mutating_source(self):
        original = copy.deepcopy(self.original)
        config = setup.cuda_config(self.original, self.root / 'server.json', 8098)
        self.assertEqual(self.original, original)
        self.assertEqual((config['backend'], config['host'], config['port']), ('cuda', '127.0.0.1', 8098))
        self.assertEqual(config['models'][0]['path'], str(self.weight))
        self.assertEqual(config['models'][0]['session_options']['qwen3_tts.perf_mode'], 'cuda_perf')
        self.assertTrue(config['lazy_load'])

    def test_existing_unrelated_config_is_never_replaced(self):
        path = self.root / setup.CONFIG_NAME
        path.write_text('{"unrelated": true}', encoding='utf-8')
        before = path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'was not changed'):
            setup.write_config(path, setup.cuda_config(self.original, self.root / 'server.json', 8098))
        self.assertEqual(path.read_bytes(), before)

    def test_extracts_both_archives_and_rejects_reuse_of_unknown_directory(self):
        a = self.root / 'binary.zip'; b = self.root / 'runtime.zip'
        with zipfile.ZipFile(a, 'w') as archive:
            archive.writestr('audiocpp_server.exe', b'fake exe')
        with zipfile.ZipFile(b, 'w') as archive:
            archive.writestr('cudart64_12.dll', b'fake dll')
        destination = setup.install_archives(self.root, [a, b])
        self.assertEqual((destination / 'audiocpp_server.exe').read_bytes(), b'fake exe')
        self.assertEqual((destination / 'cudart64_12.dll').read_bytes(), b'fake dll')
        self.assertEqual(setup.install_archives(self.root, [a, b]), destination)
        (destination / setup.MARKER).unlink()
        with self.assertRaisesRegex(RuntimeError, 'was not changed'):
            setup.install_archives(self.root, [a, b])
        self.assertTrue((destination / 'audiocpp_server.exe').exists())

    def test_unsafe_archive_paths_are_rejected(self):
        archive = self.root / 'bad.zip'
        with zipfile.ZipFile(archive, 'w') as output:
            output.writestr('../outside.exe', 'bad')
        with self.assertRaisesRegex(ValueError, 'Unexpected path'):
            setup.install_archives(self.root, [archive])
        self.assertFalse((self.root.parent / 'outside.exe').exists())


class PerModelRoutingTests(unittest.TestCase):
    def test_discovery_routes_qwen_separately_and_isolates_failures(self):
        requests = []
        def handler(request):
            requests.append(str(request.url))
            if request.url.port == 8098:
                raise httpx.ConnectError('test unavailable', request=request)
            return httpx.Response(200, json={'data': [
                {'id': 'streamtutor-tts', 'family': 'kokoro_tts', 'task': 'tts', 'mode': 'streaming'}]})
        client = httpx.Client(transport=httpx.MockTransport(handler))
        with patch.dict('os.environ', {'AUDIOCPP_BASE_URL': 'http://127.0.0.1:8097',
                                      'AUDIOCPP_QWEN3_BASE_URL': 'http://127.0.0.1:8098'}, clear=True):
            with patch('tts.audio_cpp_discovery.httpx.Client', return_value=client):
                choices = {row['id']: row for row in speech_model_choices(load_catalog())}
            self.assertEqual(audio_cpp_base_url('qwen3'), 'http://127.0.0.1:8098')
            self.assertEqual(audio_cpp_base_url('kokoro'), 'http://127.0.0.1:8097')
        self.assertEqual(choices['kokoro']['disabled_reason'], '')
        self.assertIn('not reachable', choices['qwen3']['disabled_reason'])
        self.assertEqual(len(requests), 2)


if __name__ == '__main__':
    unittest.main()
