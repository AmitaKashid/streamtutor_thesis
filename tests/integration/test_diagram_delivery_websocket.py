"""Text delivery with a diagram must not be scored as fully shown if hidden."""
import threading
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
# The websocket test uses fake providers and does not need the optional native
# llama.cpp binding. Keep a real installed binding untouched.
import importlib.util
import sys
import types
if 'llama_cpp' not in sys.modules and importlib.util.find_spec('llama_cpp') is None:
    fake = types.ModuleType('llama_cpp')
    fake.Llama, fake.llama_chat_format, fake.llama_cpp = object, types.SimpleNamespace(), types.SimpleNamespace()
    sys.modules['llama_cpp'] = fake
import frontend_api
from test_teaching_profile_websocket import FakeSTT, OneFrameSegmenter


class DiagramDeliveryWebsocketTests(unittest.TestCase):
    def run_ack(self, flag):
        fake_llm, fake_stt = object(), FakeSTT()
        acknowledged = threading.Event()
        received = []
        bridge = Mock()
        bridge.candidate_ready.return_value = True
        def ack(turn_id, *, delivered, delivery_failed=False):
            received.append((turn_id, delivered, delivery_failed))
            acknowledged.set()
            return []
        bridge.acknowledge.side_effect = ack

        def fake_pipeline(**kwargs):
            turn_id = kwargs['evaluation_turn_id']
            kwargs['event_cb']({'type':'tutor_turn_started','turn_id':turn_id,'delivery_mode':'text'})
            kwargs['evaluation_sink'](SimpleNamespace(turn_id=turn_id, generation_completed=True), 'completed')
            kwargs['event_cb']({'type':'text_complete','turn_id':turn_id,'text':'A written answer.'})

        config = {'teaching_style':'socratic','rag':False,'tts_enabled':False,
                  'tts_backend':'kokoro','stt_backend':'faster-whisper'}
        with ExitStack() as stack:
            stack.enter_context(patch.object(frontend_api, '_runtime_v1_bridge', bridge))
            stack.enter_context(patch.object(frontend_api, 'ensure_components', return_value=(fake_llm,None,None,fake_stt)))
            stack.enter_context(patch.object(frontend_api, 'get_llm_for_model', return_value=fake_llm))
            stack.enter_context(patch.object(frontend_api, 'get_stt_backend_for_backend', return_value=fake_stt))
            stack.enter_context(patch.object(frontend_api, 'start_preview_backend'))
            stack.enter_context(patch.object(frontend_api, 'VADSegmenter', OneFrameSegmenter))
            stack.enter_context(patch.object(frontend_api, 'is_valid_normal_user_text', return_value=True))
            stack.enter_context(patch.object(frontend_api, 'run_llm_tts_pipeline', side_effect=fake_pipeline))
            with TestClient(frontend_api.app).websocket_connect('/ws') as ws:
                ws.receive_json()
                ws.send_json({'action':'text_query','text':'Explain a decision tree','config':config})
                while True:
                    event=ws.receive_json()
                    if event.get('type')=='text_complete':
                        break
                payload={'action':'browser_text_finished','turn_id':event['turn_id']}
                if flag is not None:
                    payload['diagram_rendered']=flag
                ws.send_json(payload)
                self.assertTrue(acknowledged.wait(5))
        return received

    def test_hidden_or_invalid_diagram_is_not_marked_delivered(self):
        outcome = self.run_ack(False)[0]
        self.assertFalse(outcome[1])
        self.assertTrue(outcome[2])

    def test_visible_and_legacy_clients_are_marked_delivered(self):
        self.assertTrue(self.run_ack(True)[0][1])
        self.assertTrue(self.run_ack(None)[0][1])

    def test_followup_history_does_not_include_hidden_visual_program(self):
        fake_llm, fake_stt = object(), FakeSTT()
        acknowledged = threading.Event()
        bridge = Mock()
        bridge.candidate_ready.return_value = True
        def ack(_turn_id, *, delivered, delivery_failed=False):
            acknowledged.set()
            return []
        bridge.acknowledge.side_effect = ack
        captured_history = []
        answer = 'A text explanation.\n```mermaid\nflowchart TD\nA["SECRET NODE"] --> B["Outcome"]\n```\nDone.'
        def fake_pipeline(**kwargs):
            turn_id = kwargs['evaluation_turn_id']
            captured_history.append(kwargs['conversation_memory'].snapshot())
            kwargs['event_cb']({'type':'tutor_turn_started','turn_id':turn_id,'delivery_mode':'text'})
            kwargs['event_cb']({'type':'llm_chunk','turn_id':turn_id,'text':answer})
            kwargs['evaluation_sink'](SimpleNamespace(turn_id=turn_id, generation_completed=True), 'completed')
            kwargs['event_cb']({'type':'text_complete','turn_id':turn_id,'text':answer})
        config = {'teaching_style':'socratic','rag':False,'tts_enabled':False,
                  'tts_backend':'kokoro','stt_backend':'faster-whisper','conversation_context':True}
        with ExitStack() as stack:
            stack.enter_context(patch.object(frontend_api, '_runtime_v1_bridge', bridge))
            stack.enter_context(patch.object(frontend_api, 'ensure_components', return_value=(fake_llm,None,None,fake_stt)))
            stack.enter_context(patch.object(frontend_api, 'get_llm_for_model', return_value=fake_llm))
            stack.enter_context(patch.object(frontend_api, 'get_stt_backend_for_backend', return_value=fake_stt))
            stack.enter_context(patch.object(frontend_api, 'start_preview_backend'))
            stack.enter_context(patch.object(frontend_api, 'VADSegmenter', OneFrameSegmenter))
            stack.enter_context(patch.object(frontend_api, 'is_valid_normal_user_text', return_value=True))
            stack.enter_context(patch.object(frontend_api, 'run_llm_tts_pipeline', side_effect=fake_pipeline))
            with TestClient(frontend_api.app).websocket_connect('/ws') as ws:
                ws.receive_json()
                ws.send_json({'action':'text_query','text':'Explain a decision tree','config':config})
                while True:
                    event = ws.receive_json()
                    if event.get('type') == 'text_complete': break
                turn_id = event['turn_id']
                # Forged progress must not enter history. A completed ack may
                # use only the actual server-emitted text, including for old clients.
                ws.send_json({'action':'browser_text_progress','turn_id':turn_id,'text':'INVENTED'})
                ws.send_json({'action':'browser_text_finished','turn_id':turn_id,'diagram_rendered':False})
                self.assertTrue(acknowledged.wait(5))
                ws.send_json({'action':'text_query','text':'Explain another example','config':config})
                while True:
                    event = ws.receive_json()
                    if event.get('type') == 'text_complete' and event['turn_id'] != turn_id: break
        self.assertEqual(len(captured_history), 2)
        saved = captured_history[1][0]['assistant']
        self.assertIn('A text explanation.', saved)
        self.assertIn('not displayed', saved)
        self.assertNotIn('SECRET NODE', saved)
        self.assertNotIn('INVENTED', saved)


if __name__ == '__main__': unittest.main()
