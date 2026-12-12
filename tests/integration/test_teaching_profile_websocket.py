"""Exercise real websocket session routing with fake model and VAD services."""
import queue
import threading
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import frontend_api
from prompts.registry import compose_prompt
from prompts.common import VOICE_POLICY, WRITTEN_POLICY


class OneFrameSegmenter:
    def __init__(self, **_kwargs):
        self.in_speech = False
        self.voiced_ms = 0
        self.pre = []
        self.buffer = []

    def process_frame(self, _frame, _timestamp):
        return SimpleNamespace(voiced_ms=1000, audio=np.ones(8000, dtype=np.int16))

    def reset(self):
        pass


class FakeSTT:
    engine = 'fake'
    def transcribe(self, **_kwargs):
        return SimpleNamespace(text='Explain another topic')


class TeachingWebsocketTests(unittest.TestCase):
    def test_catalog_contains_editable_style_methods(self):
        response = TestClient(frontend_api.app).get('/teaching/prompts')
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual({row['id'] for row in body['styles']},
                         {'socratic', 'adaptive', 'inquiry', 'collaborative'})
        self.assertEqual(body['max_characters'], 3000)
        self.assertTrue(all('Teaching approach:' not in row['default_prompt'] for row in body['styles']))

    def test_two_voice_sessions_keep_different_instructions(self):
        seen = queue.Queue()
        fake_llm, fake_stt = object(), FakeSTT()
        config = {'teaching_style': 'socratic', 'rag': False, 'tts_enabled': False,
                  'tts_backend': 'kokoro', 'stt_backend': 'faster-whisper'}
        def capture(**kwargs):
            seen.put(kwargs['args'].teaching_prompt)
        with ExitStack() as stack:
            stack.enter_context(patch.object(frontend_api, 'ensure_components', return_value=(fake_llm, None, None, fake_stt)))
            stack.enter_context(patch.object(frontend_api, 'get_llm_for_model', return_value=fake_llm))
            stack.enter_context(patch.object(frontend_api, 'get_stt_backend_for_backend', return_value=fake_stt))
            stack.enter_context(patch.object(frontend_api, 'start_preview_backend'))
            stack.enter_context(patch.object(frontend_api, 'VADSegmenter', OneFrameSegmenter))
            stack.enter_context(patch.object(frontend_api, 'is_valid_normal_user_text', return_value=True))
            stack.enter_context(patch.object(frontend_api, 'run_llm_tts_pipeline', side_effect=capture))
            client = TestClient(frontend_api.app)
            first = stack.enter_context(client.websocket_connect('/ws'))
            second = stack.enter_context(client.websocket_connect('/ws'))
            first.receive_json(); second.receive_json()
            for ws in (first, second):
                ws.send_json({'action': 'start_stream', 'config': config})
                while True:
                    event = ws.receive_json()
                    if event.get('type') == 'stage' and event.get('value') == 'listening':
                        break
            for ws, text in ((first, 'Use cooking examples.'), (second, 'Use bicycle examples.')):
                ws.send_json({'action': 'set_teaching_profile', 'revision': 1,
                              'teaching_style': 'socratic', 'teaching_prompt': text})
                while ws.receive_json().get('type') != 'teaching_profile_applied':
                    pass
            first.send_json({'action': 'audio_frame', 'data': [0] * 320})
            self.assertEqual(seen.get(timeout=5), 'Use cooking examples.')
            second.send_json({'action': 'audio_frame', 'data': [0] * 320})
            self.assertEqual(seen.get(timeout=5), 'Use bicycle examples.')

    def test_typed_and_continuous_voice_use_session_profile_without_mutating_current_turn(self):
        seen = queue.Queue()
        first_started = threading.Event()
        release_first = threading.Event()
        fake_llm = object()
        fake_stt = FakeSTT()

        def fake_pipeline(**kwargs):
            args = kwargs['args']
            snapshot = (args.teaching_style, args.teaching_prompt, kwargs['transcript'], args.tts_enabled)
            if kwargs['transcript'] == 'First typed question':
                first_started.set()
                if not release_first.wait(5):
                    raise TimeoutError('test did not release first turn')
            # The frozen configuration must still compose the exact method.
            prompt = compose_prompt(style=args.teaching_style, user_query=kwargs['transcript'],
                                    teaching_prompt=args.teaching_prompt,
                                    output_mode='spoken' if args.tts_enabled else 'written')
            seen.put((snapshot, prompt))

        config = {'teaching_style': 'socratic', 'teaching_prompt': 'Use bicycle examples.',
                  'rag': False, 'tts_enabled': False, 'tts_backend': 'kokoro',
                  'stt_backend': 'faster-whisper'}
        with ExitStack() as stack:
            stack.enter_context(patch.object(frontend_api, 'ensure_components', return_value=(fake_llm, None, None, fake_stt)))
            stack.enter_context(patch.object(frontend_api, 'get_llm_for_model', return_value=fake_llm))
            stack.enter_context(patch.object(frontend_api, 'get_stt_backend_for_backend', return_value=fake_stt))
            stack.enter_context(patch.object(frontend_api, 'get_tts_engine_for_backend', return_value=object()))
            stack.enter_context(patch.object(frontend_api, 'live_caption_model', return_value=None))
            stack.enter_context(patch.object(frontend_api, 'start_preview_backend'))
            stack.enter_context(patch.object(frontend_api, 'VADSegmenter', OneFrameSegmenter))
            stack.enter_context(patch.object(frontend_api, 'is_valid_normal_user_text', return_value=True))
            stack.enter_context(patch.object(frontend_api, 'run_llm_tts_pipeline', side_effect=fake_pipeline))
            client = TestClient(frontend_api.app)
            with client.websocket_connect('/ws') as ws:
                self.assertEqual(ws.receive_json()['type'], 'stage')
                ws.send_json({'action': 'text_query', 'text': 'First typed question', 'config': config})
                self.assertTrue(first_started.wait(5))
                # Changing speech while a request is running cannot mutate that request.
                ws.send_json({'action': 'set_speech_output', 'tts_enabled': True})
                ws.send_json({'action': 'set_teaching_profile', 'revision': 1,
                              'teaching_style': 'inquiry', 'teaching_prompt': 'Use music examples.'})
                while True:
                    event = ws.receive_json()
                    if event['type'] == 'teaching_profile_applied':
                        break
                self.assertEqual(event['revision'], 1)
                self.assertTrue(event['data']['custom'])
                release_first.set()
                first, first_prompt = seen.get(timeout=5)
                self.assertEqual(first[:2], ('socratic', 'Use bicycle examples.'))
                self.assertFalse(first[3])
                self.assertIn('Use bicycle examples.', first_prompt)
                self.assertIn(WRITTEN_POLICY, first_prompt)
                # Wait until the first generation releases the pipeline lock.
                while True:
                    if ws.receive_json()['type'] == 'assistant_done':
                        break
                voice_config = {**config, 'teaching_style': 'inquiry', 'teaching_prompt': 'Use music examples.'}
                ws.send_json({'action': 'start_stream', 'config': voice_config})
                while True:
                    event = ws.receive_json()
                    if event.get('type') == 'stage' and event.get('value') == 'listening':
                        break
                # Edit while continuous listening remains on; no restart action.
                ws.send_json({'action': 'set_teaching_profile', 'revision': 2,
                              'teaching_style': 'inquiry', 'teaching_prompt': 'Use cooking examples.'})
                while True:
                    event = ws.receive_json()
                    if event.get('type') == 'teaching_profile_applied' and event.get('revision') == 2:
                        break
                ws.send_json({'action': 'set_teaching_profile', 'revision': 3,
                              'teaching_style': 'inquiry', 'teaching_prompt': 'x' * 3001})
                while True:
                    event = ws.receive_json()
                    if event.get('type') == 'teaching_profile_error' and event.get('revision') == 3:
                        break
                self.assertIn('3000', event['message'])
                # Toggle without restarting continuous listening.
                ws.send_json({'action': 'set_speech_output', 'tts_enabled': True})
                ws.send_json({'action': 'audio_frame', 'data': [0] * 320})
                second, second_prompt = seen.get(timeout=5)
                self.assertEqual(second[:2], ('inquiry', 'Use cooking examples.'))
                self.assertEqual(second[2], 'Explain another topic')
                self.assertTrue(second[3])
                self.assertIn('Use cooking examples.', second_prompt)
                self.assertIn(VOICE_POLICY, second_prompt)


if __name__ == '__main__':
    unittest.main()
