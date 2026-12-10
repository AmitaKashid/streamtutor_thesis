"""Exercise Breeze provisioning and safe launcher behavior without model downloads."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import setup_audio_cpp_breeze as breeze
from scripts import start_streamtutor_resume as launcher
from tts.audio_cpp_catalog import load_catalog


class BreezeSetupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        for path in (self.root / 'bin' / 'audiocpp_server.exe',
                     self.root / 'espeak-env' / 'Scripts' / 'python.exe'):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.weights = self.root / 'models' / breeze.PACKAGE.name
        self.weights.parent.mkdir()
        self.weights.write_bytes(b'fixture')

    def test_isolated_config_and_catalog_agree_and_existing_config_is_unchanged(self):
        existing = self.root / 'server.json'
        original = b'{"models": [{"id": "my-existing-voice"}]}'
        existing.write_bytes(original)
        with mock.patch.object(breeze, 'download', return_value=self.weights) as download:
            config_path = breeze.prepare(self.root)
            self.assertEqual(config_path, breeze.prepare(self.root))
        config = json.loads(config_path.read_text())
        profile = load_catalog()['breeze2']
        entry = config['models'][0]
        self.assertEqual((entry['id'], entry['family'], entry['task'], entry['mode']),
                         (profile.server_model, profile.family, profile.task, profile.mode))
        self.assertEqual((config['host'], config['port'], config['backend']), ('127.0.0.1', 8099, 'cpu'))
        self.assertEqual((profile.sample_rate, profile.channels), (24000, 1))
        self.assertTrue(config['lazy_load'])
        self.assertEqual(config['max_loaded_models'], 1)
        self.assertEqual(existing.read_bytes(), original)
        self.assertEqual(download.call_count, 2)

    def test_incomplete_cpu_install_does_not_download(self):
        (self.root / 'bin' / 'audiocpp_server.exe').unlink()
        with mock.patch.object(breeze, 'download') as download:
            with self.assertRaisesRegex(RuntimeError, 'incomplete'):
                breeze.prepare(self.root)
        download.assert_not_called()

    def test_different_existing_breeze_config_is_not_overwritten(self):
        target = self.root / breeze.CONFIG_NAME
        original = b'{"custom": "keep"}'
        target.write_bytes(original)
        with mock.patch.object(breeze, 'download', return_value=self.weights):
            with self.assertRaisesRegex(RuntimeError, 'was not changed'):
                breeze.prepare(self.root)
        self.assertEqual(target.read_bytes(), original)

    def test_launcher_does_not_touch_an_occupied_incompatible_port(self):
        with mock.patch.object(launcher, 'is_free', return_value=False), \
             mock.patch.object(launcher, 'breeze_server_ready', return_value=False), \
             mock.patch.object(launcher, 'new_window') as window, \
             mock.patch.object(breeze, 'prepare') as prepare:
            launcher.prepare_breeze_server({})
        prepare.assert_not_called()
        window.assert_not_called()

    def test_launcher_rechecks_port_after_download_before_starting(self):
        with mock.patch.object(launcher, 'is_free', side_effect=[True, False]), \
             mock.patch.object(launcher, 'breeze_server_ready', return_value=False), \
             mock.patch.object(launcher, 'new_window') as window, \
             mock.patch.object(breeze, 'prepare', return_value=self.root / breeze.CONFIG_NAME):
            launcher.prepare_breeze_server({})
        window.assert_not_called()

    def test_launcher_starts_the_isolated_server_after_preparation(self):
        config = self.root / breeze.CONFIG_NAME
        env = {'AUDIOCPP_BREEZE2_BASE_URL': 'http://127.0.0.1:8099'}
        with mock.patch.object(launcher, 'is_free', return_value=True), \
             mock.patch.object(launcher, 'breeze_server_ready', return_value=True), \
             mock.patch.object(launcher, 'new_window') as window, \
             mock.patch.object(breeze, 'prepare', return_value=config):
            launcher.prepare_breeze_server(env)
        args = window.call_args.args[0]
        self.assertIn('-ConfigPath', args)
        self.assertEqual(args[args.index('-ConfigPath') + 1], str(config))
        self.assertEqual(window.call_args.kwargs['env'], env)

    def test_healthy_server_must_expose_the_compatible_breeze_model(self):
        healthy = {'status': 'ok', 'backend': 'cpu'}
        model = {'id': 'streamtutor-breeze2', 'family': 'breeze_tts', 'task': 'tts', 'mode': 'streaming'}
        with mock.patch.object(launcher, 'json_at', side_effect=[healthy, {'data': [model]}]):
            self.assertTrue(launcher.breeze_server_ready())
        with mock.patch.object(launcher, 'json_at', side_effect=[healthy, {'data': [{**model, 'mode': 'offline'}]}]):
            self.assertFalse(launcher.breeze_server_ready())
        with mock.patch.object(launcher, 'json_at', return_value={'status': 'ok', 'backend': 'cuda'}):
            self.assertFalse(launcher.breeze_server_ready())

    def test_launcher_routes_breeze_when_cuda_is_available(self):
        helper = SimpleNamespace(ensure_cuda_server=mock.Mock(return_value={'models'}),
                                 startup_environment=mock.Mock(return_value={'original': 'kept'}),
                                 MULTI_IDS={'models'}, BREEZE_ID='streamtutor-breeze2',
                                 CUDA_URL='http://127.0.0.1:8098')
        with mock.patch.object(launcher, 'load_fast_helper', return_value=helper), \
             mock.patch('scripts.prepare_audio_cpp_cuda_multi.prepare', return_value=self.root / 'config.json'):
            env = launcher.prepare_audio_routes()
        self.assertEqual(env['AUDIOCPP_BREEZE2_BASE_URL'], 'http://127.0.0.1:8099')
        self.assertEqual(env['original'], 'kept')

    def test_launcher_enables_managed_route_for_registered_cuda_breeze(self):
        helper = SimpleNamespace(ensure_cuda_server=mock.Mock(return_value={'models', 'streamtutor-breeze2'}),
                                 startup_environment=mock.Mock(return_value={}), MULTI_IDS={'models'},
                                 BREEZE_ID='streamtutor-breeze2', CUDA_URL='http://127.0.0.1:8098')
        with mock.patch.object(launcher, 'load_fast_helper', return_value=helper), \
             mock.patch('scripts.prepare_audio_cpp_cuda_multi.prepare', return_value=self.root / 'config.json'):
            env = launcher.prepare_audio_routes()
        self.assertEqual(env['AUDIOCPP_BREEZE2_BASE_URL'], helper.CUDA_URL)
        self.assertEqual(env['STREAMTUTOR_MANAGED_BREEZE'], '1')


if __name__ == '__main__':
    unittest.main()
