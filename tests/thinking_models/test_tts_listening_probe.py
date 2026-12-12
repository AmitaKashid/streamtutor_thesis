"""Validate the listening probe without audio models or external services."""
import json
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import compare_tts_phrasing as probe
import test_audio_cpp_engine as engine_tests


class FakeEngine:
    def __init__(self):
        self.cfg = SimpleNamespace(sample_rate=24000)
        self.requests = []

    def for_request(self):
        return self

    def stream_text(self, events):
        self.requests.extend(event.text for event in events)
        yield np.zeros((2400, 1), dtype=np.float32), 24000


class ListeningProbeTests(unittest.TestCase):
    def test_comparison_has_identical_text_and_first_fragment(self):
        variants = probe.build_variants()
        split, joined = variants['split'], variants['joined']
        self.assertEqual(''.join(event.text for event in split), ''.join(event.text for event in joined))
        self.assertEqual(split[0].text, joined[0].text)
        self.assertLess(len(joined), len(split))
        self.assertTrue(joined[-1].is_final)

    def test_render_writes_a_valid_wav_and_sends_every_segment_in_order(self):
        engine = FakeEngine()
        segments = probe.build_variants()['joined']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.wav'
            stats = probe.render(engine, segments, path)
            with wave.open(str(path), 'rb') as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (24000, 1, 2))
                self.assertEqual(wav.getnframes(), 2400 * len(segments))
            self.assertEqual(engine.requests, [event.text for event in segments])
            self.assertEqual(stats['segments'], len(segments))
            self.assertGreater(stats['audio_s'], 0)

    def test_qwen_policy_comparison_has_same_text_and_first_phrase(self):
        variants = probe.build_qwen_policy_variants()
        previous, candidate = variants['previous_thresholds'], variants['candidate_thresholds']
        self.assertEqual(''.join(event.text for event in previous),
                         ''.join(event.text for event in candidate))
        self.assertEqual(previous[0].text, candidate[0].text)
        self.assertLess(len(candidate), len(previous))
        self.assertTrue(candidate[-1].is_final)

    def test_voice_comparison_uses_identical_text_and_rejects_duplicate_voices(self):
        voices = probe.build_qwen_voice_variants('Vivian', 'Aiden')
        self.assertEqual([x.text for x in voices['Vivian']], [x.text for x in voices['Aiden']])
        with self.assertRaises(ValueError):
            probe.build_qwen_voice_variants('Vivian', 'Vivian')

    def test_command_writes_both_samples_and_key_against_audio_cpp_protocol(self):
        fixture = engine_tests.AudioCppEngineTest('test_registration_stream_format_and_pcm')
        fixture.setUp()
        try:
            fixture.server.entry = {'id': 'streamtutor-tts', 'family': 'kokoro_tts',
                                    'task': 'tts', 'mode': 'streaming'}
            fixture.server.events = [engine_tests.audio_event([1200] * 2400),
                                     {'type': 'speech.audio.done'}, '[DONE]']
            with tempfile.TemporaryDirectory() as tmp:
                with patch.object(probe.tempfile, 'mkdtemp', return_value=tmp):
                    self.assertEqual(probe.main(['--model', 'kokoro', '--url', fixture.cfg.base_url]), 0)
                key = json.loads((Path(tmp) / 'comparison-key.json').read_text())
                self.assertEqual({result['variant'] for result in key['results'].values()}, {'split', 'joined'})
                self.assertTrue((Path(tmp) / 'sample-A.wav').is_file())
                self.assertTrue((Path(tmp) / 'sample-B.wav').is_file())
                self.assertEqual(fixture.server.requests[0]['input'], 'Hello there.')
        finally:
            fixture.tearDown()

    def test_qwen_policy_command_uses_real_audio_cpp_request_contract(self):
        fixture = engine_tests.AudioCppEngineTest('test_registration_stream_format_and_pcm')
        fixture.setUp()
        try:
            fixture.server.entry = {'id': 'streamtutor-qwen3', 'family': 'qwen3_tts',
                                    'task': 'tts', 'mode': 'streaming'}
            fixture.server.events = [engine_tests.audio_event([1200] * 2400),
                                     {'type': 'speech.audio.done'}, '[DONE]']
            with tempfile.TemporaryDirectory() as tmp:
                with patch.object(probe.tempfile, 'mkdtemp', return_value=tmp):
                    self.assertEqual(probe.main(['--model', 'qwen3', '--comparison', 'qwen-policy',
                                                 '--voice', 'Ryan', '--url', fixture.cfg.base_url]), 0)
                key = json.loads((Path(tmp) / 'comparison-key.json').read_text())
                self.assertEqual({value['variant'] for value in key['results'].values()},
                                 {'previous_thresholds', 'candidate_thresholds'})
                self.assertEqual(key['comparison'], 'qwen-policy')
                self.assertTrue(all(request['model'] == 'streamtutor-qwen3' for request in fixture.server.requests))
                self.assertTrue(all(request['voice'] == 'Ryan' for request in fixture.server.requests))
        finally:
            fixture.tearDown()

    def test_voice_comparison_sends_two_presets_and_keeps_each_sample_text_identical(self):
        fixture = engine_tests.AudioCppEngineTest('test_registration_stream_format_and_pcm')
        fixture.setUp()
        try:
            fixture.server.entry = {'id': 'streamtutor-qwen3', 'family': 'qwen3_tts',
                                    'task': 'tts', 'mode': 'streaming'}
            fixture.server.events = [engine_tests.audio_event([1200] * 2400),
                                     {'type': 'speech.audio.done'}, '[DONE]']
            with tempfile.TemporaryDirectory() as tmp:
                with patch.object(probe.tempfile, 'mkdtemp', return_value=tmp):
                    result = probe.main(['--model', 'qwen3', '--comparison', 'qwen-voices',
                                         '--voice', 'Vivian', '--second-voice', 'Aiden',
                                         '--url', fixture.cfg.base_url])
                self.assertEqual(result, 0)
                key = json.loads((Path(tmp) / 'comparison-key.json').read_text())
                self.assertEqual({value['variant'] for value in key['results'].values()}, {'Vivian', 'Aiden'})
                requests = [r for r in fixture.server.requests if r['input'] != 'Hello there.']
                by_voice = {name: [r['input'] for r in requests if r['voice'] == name]
                            for name in ('Vivian', 'Aiden')}
                self.assertTrue(by_voice['Vivian'])
                self.assertEqual(by_voice['Vivian'], by_voice['Aiden'])
                self.assertTrue(all(r['options']['language'] == 'en' for r in requests))
        finally:
            fixture.tearDown()


if __name__ == '__main__':
    unittest.main()
