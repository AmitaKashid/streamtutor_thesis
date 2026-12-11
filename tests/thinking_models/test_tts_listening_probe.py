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


if __name__ == '__main__':
    unittest.main()
