"""Exercise model routing and non-destructive server registration."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from tts.audio_cpp_catalog import DEFAULT_CATALOG, get_model, load_catalog, speech_models
from scripts.register_audio_cpp_model import register


class SpeechCatalogTest(unittest.TestCase):
    def setUp(self):
        speech_models.cache_clear()

    def tearDown(self):
        speech_models.cache_clear()

    def test_existing_names_map_to_expected_models_and_modes(self):
        models = load_catalog()
        self.assertEqual(list(models), ['kokoro', 'chatterbox', 'chatterbox_stream', 'voxtral', 'qwen3', 'breeze2'])
        self.assertEqual(models['kokoro'].server_model, 'streamtutor-tts')
        self.assertEqual(models['chatterbox'].mode, 'offline')
        self.assertEqual(models['voxtral'].family, 'voxtral_tts')
        self.assertEqual(models['qwen3'].family, 'qwen3_tts')
        self.assertEqual(models['breeze2'].family, 'breeze_tts')
        self.assertEqual(len({m.server_model for m in models.values()}), 5)
        self.assertNotIn('audio_cpp', models)
        segment_model = get_model('chatterbox_stream')
        self.assertEqual(segment_model.server_model, models['chatterbox'].server_model)
        self.assertEqual(segment_model.mode, 'offline')
        self.assertIn('segments', segment_model.label)

    def test_new_model_can_be_added_without_python_changes(self):
        document = json.loads(DEFAULT_CATALOG.read_text(encoding='utf-8'))
        document['models'].append({
            'id': 'new_voice', 'label': 'New Voice', 'server_model': 'new-voice-v1',
            'family': 'pocket_tts', 'task': 'tts', 'mode': 'offline',
            'sample_rate': 24000, 'channels': 1,
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            path.write_text(json.dumps(document), encoding='utf-8')
            with patch.dict('os.environ', {'AUDIOCPP_MODEL_CATALOG': str(path)}):
                self.assertEqual(get_model('new_voice').server_model, 'new-voice-v1')

    def test_bad_catalogs_are_rejected(self):
        original = json.loads(DEFAULT_CATALOG.read_text(encoding='utf-8'))
        variants = []
        duplicate = copy.deepcopy(original); duplicate['models'].append(duplicate['models'][0]); variants.append(duplicate)
        invalid_rate = copy.deepcopy(original); invalid_rate['models'][0]['sample_rate'] = True; variants.append(invalid_rate)
        invalid_id = copy.deepcopy(original); invalid_id['models'][0]['id'] = '../other'; variants.append(invalid_id)
        bad_field = copy.deepcopy(original); bad_field['models'][0]['typo'] = 1; variants.append(bad_field)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            for value in variants:
                with self.subTest(value=value):
                    path.write_text(json.dumps(value), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        load_catalog(path)


class ModelRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.config = self.root / 'server.json'
        self.original = {'host': '127.0.0.1', 'models': [
            {'id': 'streamtutor-tts', 'family': 'kokoro_tts', 'path': 'kokoro.gguf',
             'task': 'tts', 'mode': 'streaming'}]}
        self.raw = json.dumps(self.original).encode()
        self.config.write_bytes(self.raw)
        self.weights = self.root / 'model.gguf'
        self.weights.write_bytes(b'fake weights')

    def tearDown(self):
        self.directory.cleanup()

    def test_register_preserves_original_entries_and_creates_backup(self):
        register(self.config, 'voxtral', self.weights)
        result = json.loads(self.config.read_text(encoding='utf-8'))
        self.assertEqual(result['models'][0], self.original['models'][0])
        self.assertEqual(result['models'][1]['id'], 'streamtutor-voxtral')
        self.assertEqual(result['models'][1]['family'], 'voxtral_tts')
        self.assertEqual(result['models'][1]['mode'], 'streaming')
        self.assertEqual((self.root / 'server.json.backup-1').read_bytes(), self.raw)
        after = self.config.read_bytes()
        self.assertIn('already registered', register(self.config, 'voxtral', self.weights))
        self.assertEqual(self.config.read_bytes(), after)

    def test_conflicts_and_missing_reference_never_change_config(self):
        register(self.config, 'voxtral', self.weights)
        after = self.config.read_bytes()
        other = self.root / 'other.gguf'; other.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'different settings'):
            register(self.config, 'voxtral', other)
        with self.assertRaisesRegex(ValueError, 'reference WAV'):
            register(self.config, 'chatterbox', self.weights)
        with self.assertRaisesRegex(ValueError, 'reference WAV'):
            register(self.config, 'chatterbox_stream', self.weights)
        self.assertEqual(self.config.read_bytes(), after)

    def test_chatterbox_reference_is_configured_on_the_server(self):
        voice = self.root / 'voice.wav'
        with wave.open(str(voice), 'wb') as wav:
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000)
            wav.writeframes(b'\x00\x00')
        register(self.config, 'chatterbox', self.weights, voice)
        entry = json.loads(self.config.read_text(encoding='utf-8'))['models'][-1]
        self.assertEqual(entry['mode'], 'offline')
        self.assertEqual(entry['default_voice_preset']['voice_ref'], str(voice.resolve()))

    def test_bad_reference_wav_is_not_registered(self):
        voice = self.root / 'bad.wav'; voice.write_bytes(b'not wave')
        with self.assertRaisesRegex(ValueError, 'Invalid reference WAV'):
            register(self.config, 'chatterbox', self.weights, voice)
        self.assertEqual(self.config.read_bytes(), self.raw)

    def test_concurrent_server_config_edit_is_not_overwritten(self):
        replacement = b'{"models": [], "edited": true}'
        with patch('scripts.register_audio_cpp_model.shutil.copymode',
                   side_effect=lambda *_: self.config.write_bytes(replacement)):
            with self.assertRaisesRegex(ValueError, 'changed during registration'):
                register(self.config, 'voxtral', self.weights)
        self.assertEqual(self.config.read_bytes(), replacement)
        self.assertEqual((self.root / 'server.json.backup-1').read_bytes(), self.raw)

    def test_registration_command_accepts_a_model_selection(self):
        script = Path(__file__).resolve().parents[2] / 'scripts' / 'register_audio_cpp_model.py'
        result = subprocess.run([sys.executable, str(script), 'voxtral', '--model-path', str(self.weights),
                                 '--server-config', str(self.config)], capture_output=True, text=True, check=True)
        self.assertIn('Registered voxtral', result.stdout)
        self.assertEqual(json.loads(self.config.read_text(encoding='utf-8'))['models'][-1]['family'], 'voxtral_tts')


if __name__ == '__main__':
    unittest.main()
