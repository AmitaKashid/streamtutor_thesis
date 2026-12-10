"""Exercise the websocket configuration transition without loading models."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


class SpeechConfigSwitchTests(unittest.TestCase):
    def test_initial_selection_is_remembered_and_only_a_change_resets_playback(self):
        path = Path(__file__).resolve().parents[2] / 'frontend_api.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        node = copy.deepcopy(next(item for item in ast.walk(tree)
                                  if isinstance(item, ast.FunctionDef) and item.name == 'apply_config'))
        node.body = [ast.Global(names=item.names) if isinstance(item, ast.Nonlocal) else item
                     for item in node.body]
        module = ast.Module(body=[node], type_ignores=[])
        playback = Mock()
        engine = SimpleNamespace(_server_backend='cuda', cfg=SimpleNamespace(base_url='http://127.0.0.1:8098'),
                                 buffer_segment_playback=False)
        def make_args(config):
            return SimpleNamespace(stt_backend='faster-whisper', tts_backend=config['tts'], tts_enabled=True,
                                   llm_model=config['llm'], llm_server_url='http://127.0.0.1:8000',
                                   llm_backend='remote', rag=False, rag_top_k=2,
                                   teaching_style='socratic', conversation_context=True,
                                   conversation_max_turns=5, audio_cpp_captions='acoustic')
        memory = SimpleNamespace(max_turns=5)
        env = {
            '_speech_resources': None, 'args': make_args({'tts': 'kokoro', 'llm': 'llama'}),
            'conversation_memory': memory, 'retriever': None, 'tts_engine': None, 'active_config': {},
            'llm': None, 'stt_backend': None, 'last_applied_tts_backend': None,
            'last_applied_llm_model': None, 'build_pipeline_args': make_args,
            'get_llm_for_model': lambda _model: object(),
            'get_tts_engine_for_backend': lambda _model, _url: engine,
            'get_stt_backend_for_backend': lambda _model: object(),
            'conversation_delivery': Mock(), 'active_audio_turn_id': 'turn', 'playback': playback,
            'browser_audio_active': Mock(), 'tts_busy': Mock(), 'drain_after_tts': Mock(),
            'segmenter': Mock(), 'interrupt_segmenter': Mock(), 'reset_partial_state': Mock(),
            'reset_tts_probe_state': Mock(), 'clear_frontend_transcript': Mock(),
            'effective_config_payload': lambda _args: {}, 'emit_from_thread': Mock(),
        }
        exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), env)
        env['apply_config']({'tts': 'kokoro', 'llm': 'llama'})
        self.assertEqual(env['last_applied_tts_backend'], 'kokoro')
        playback.stop_now.assert_not_called()
        env['apply_config']({'tts': 'breeze2', 'llm': 'llama'})
        playback.stop_now.assert_called_once()
        self.assertEqual(env['last_applied_tts_backend'], 'breeze2')
        env['apply_config']({'tts': 'breeze2', 'llm': 'llama'})
        playback.stop_now.assert_called_once()


if __name__ == '__main__':
    unittest.main()
