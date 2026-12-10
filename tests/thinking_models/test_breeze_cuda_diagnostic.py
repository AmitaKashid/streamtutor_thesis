import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import probe_breeze_cuda as diagnostic


class DiagnosticTests(unittest.TestCase):
    def test_listener_validation_accepts_only_the_expected_process(self):
        rows = [{'port': 8095, 'pid': 12, 'name': 'python.exe',
                 'command': '"C:\\Python311\\python.exe" -m uvicorn mega_asr_server:app --host 127.0.0.1 --port 8095'}]
        with mock.patch.object(diagnostic.subprocess, 'run', return_value=SimpleNamespace(stdout=json.dumps(rows))):
            self.assertEqual(diagnostic.ps_listeners()[8095]['pid'], 12)
        rows[0]['command'] = 'python.exe -m unrelated_server --port 8095'
        with mock.patch.object(diagnostic.subprocess, 'run', return_value=SimpleNamespace(stdout=json.dumps(rows))):
            with self.assertRaisesRegex(RuntimeError, 'nothing was stopped'):
                diagnostic.ps_listeners()

    def test_low_gpu_memory_restores_only_the_verified_paused_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            root = home / 'llmtutor'
            install = home / 'audio-cpp'
            for path in (root / '.venv/Scripts/python.exe', root / 'scripts/probe_breeze_continuity.py',
                         root / 'mega_asr_runtime/.venv/Scripts/python.exe',
                         install / 'bin-cuda12.4-v0.9.7/audiocpp_server.exe', install / 'model.gguf'):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            model = {'id': 'streamtutor-breeze2', 'family': 'breeze_tts',
                     'task': 'tts', 'mode': 'streaming', 'path': str(install / 'model.gguf')}
            (install / 'server-breeze2-cpu.json').write_text(json.dumps({'models': [model]}))
            row = {'pid': 12, 'command': 'verified'}
            models = [{'id': value} for value in ('streamtutor-tts', 'streamtutor-qwen3',
                                                    'streamtutor-chatterbox', 'streamtutor-voxtral')]
            with mock.patch.object(diagnostic, 'ROOT', root), \
                 mock.patch.object(diagnostic, 'INSTALL', install), \
                 mock.patch.object(diagnostic, 'windows_host', return_value=True), \
                 mock.patch.object(diagnostic, 'port_free', return_value=True), \
                 mock.patch.object(diagnostic, 'ps_listeners', return_value={8095: row}), \
                 mock.patch.object(diagnostic, 'request_json', side_effect=[{'status': 'ok', 'backend': 'cuda'},
                                                                             {'data': models}, {'unloaded': []}]), \
                 mock.patch.object(diagnostic, 'free_gpu_mib', return_value=100), \
                 mock.patch.object(diagnostic.os, 'kill') as kill, \
                 mock.patch.object(diagnostic, 'restart_service') as restart, \
                 mock.patch.object(diagnostic.subprocess, 'Popen') as server, \
                 mock.patch('builtins.input', return_value=''):
                self.assertEqual(diagnostic.main(), 2)
            kill.assert_called_once()
            restart.assert_called_once_with(8095)
            server.assert_not_called()

    def test_unload_failure_still_restores_a_paused_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            root = home / 'llmtutor'
            install = home / 'audio-cpp'
            for path in (root / '.venv/Scripts/python.exe', root / 'scripts/probe_breeze_continuity.py',
                         root / 'mega_asr_runtime/.venv/Scripts/python.exe',
                         install / 'bin-cuda12.4-v0.9.7/audiocpp_server.exe', install / 'model.gguf'):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            model = {'id': 'streamtutor-breeze2', 'family': 'breeze_tts',
                     'task': 'tts', 'mode': 'streaming', 'path': str(install / 'model.gguf')}
            (install / 'server-breeze2-cpu.json').write_text(json.dumps({'models': [model]}))
            row = {'pid': 12, 'command': 'verified'}
            models = [{'id': value} for value in ('streamtutor-tts', 'streamtutor-qwen3',
                                                    'streamtutor-chatterbox', 'streamtutor-voxtral')]
            with mock.patch.object(diagnostic, 'ROOT', root), \
                 mock.patch.object(diagnostic, 'INSTALL', install), \
                 mock.patch.object(diagnostic, 'windows_host', return_value=True), \
                 mock.patch.object(diagnostic, 'port_free', return_value=True), \
                 mock.patch.object(diagnostic, 'ps_listeners', return_value={8095: row}), \
                 mock.patch.object(diagnostic, 'request_json', side_effect=[{'status': 'ok', 'backend': 'cuda'},
                                                                             {'data': models}, OSError('server failed')]), \
                 mock.patch.object(diagnostic.os, 'kill'), \
                 mock.patch.object(diagnostic, 'restart_service') as restart, \
                 mock.patch('builtins.input', return_value=''):
                with self.assertRaisesRegex(OSError, 'server failed'):
                    diagnostic.main()
            restart.assert_called_once_with(8095)


if __name__ == '__main__':
    unittest.main()
