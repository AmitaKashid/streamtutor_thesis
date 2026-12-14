"""Exercise the browser speech/text protocol through the real pipeline function."""
import ast
import contextlib
import io
import os
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
from app.word_alignment import WordAlignmentError
from llm.llmcli.providers.base import GenerationLengthLimitError
from llm.llmcli.common.prosody_chunker import ProsodyChunker, ProsodyChunkerConfig
from llm.llmcli.common.speech_batching import join_ready_fragments

from test_pipeline_failure import load_pipeline


class FakeChunker:
    def __init__(self, _config):
        self.tail = ''

    def feed(self, pieces):
        for piece in pieces:
            if piece == 'tail':
                self.tail = 'Final tail.'
            else:
                yield piece

    def flush(self):
        return self.tail


class FakeTimer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.t0


class StreamingTTS:
    def __init__(self, empty=False):
        self.requests = []
        self.empty = empty

    def supports_streaming_input(self):
        return True

    def stream_text(self, events, **_kwargs):
        events = list(events)
        self.requests.append([event.text for event in events])
        if not self.empty:
            yield [1], 24000
            yield [2], 24000


class ChunkedTTS:
    def __init__(self):
        self.requests = []

    def synthesize(self, **kwargs):
        self.requests.append(kwargs['text'])
        return [1], 24000


def run_pipeline(mode, tts, *, enabled=True, pieces=None, callback=None, llm=None, chunker=FakeChunker, word_aligner=None, immediate=False, streaming_caption_model=None, conversation_memory=None, defer_browser_memory=False, caption_mode=None, args_overrides=None, evaluation_sink=None, composer=None, transcript='test question'):
    run = load_pipeline()
    run.__globals__.update({
        'Timer': FakeTimer,
        'ProsodyChunker': chunker,
        'np_audio_to_pcm16_base64': lambda audio: ('pcm', 1),
        'torch_to_np_tc': lambda wav: wav,
        'np': np,
        'join_ready_fragments': join_ready_fragments,
    })
    if composer is not None:
        run.__globals__['compose_prompt'] = composer
    if issubclass(chunker, ProsodyChunker):
        run.__globals__['ProsodyChunkerConfig'] = ProsodyChunkerConfig
    playback = Mock()
    playback.interrupted = threading.Event()
    if llm is None:
        llm = types.SimpleNamespace(stream=lambda prompt: iter(
            pieces if pieces is not None else ['First.', '😊', 'Again.', 'Again.', 'tail']
        ))
    args = types.SimpleNamespace(
        min_words=1, tts_enabled=enabled, mode=mode, teaching_style='default',
        chunk_first=80, chunk_mid=100, chunk_later=200, chunk_wait=1,
        browser_audio=True, voice_prompt=None,
        stream_audio_immediately=immediate,
        audio_cpp_captions=caption_mode,
        conversation_context=conversation_memory is not None,
    )
    for key, value in (args_overrides or {}).items():
        setattr(args, key, value)
    events = []

    def emit(event):
        events.append(event)
        if callback:
            callback(event, playback)

    active = threading.Event()
    active.set()
    try:
        run(transcript=transcript, stt_time=0, total_timer=FakeTimer(), llm=llm,
            tts_engine=tts, retriever=None, args=args, playback=playback,
            pipeline_active=active, judge=None, evaluation_sink=evaluation_sink,
            evaluation_turn_id='turn-1', event_cb=emit,
            word_aligner=word_aligner, streaming_caption_model=streaming_caption_model,
            conversation_memory=conversation_memory, defer_browser_memory=defer_browser_memory)
    except Exception as exc:
        exc.events = events
        raise
    return events


class SpeechTextSegmentsTest(unittest.TestCase):
    def test_actual_pipeline_sends_selected_delivery_policy_to_llm(self):
        from prompts.common import VOICE_POLICY, WRITTEN_POLICY
        from prompts.registry import compose_prompt

        for enabled in (False, True):
            with self.subTest(tts_enabled=enabled):
                seen = []
                def stream(prompt):
                    seen.append(prompt)
                    yield 'A complete answer.'
                llm = types.SimpleNamespace(stream=stream)
                run_pipeline('stream-input', StreamingTTS() if enabled else None,
                             enabled=enabled, llm=llm, immediate=True, composer=compose_prompt,
                             args_overrides={'teaching_style': 'socratic', 'teaching_prompt': 'Use bike examples.'})
                self.assertEqual(len(seen), 1)
                self.assertIn('Use bike examples.', seen[0])
                self.assertIn(VOICE_POLICY if enabled else WRITTEN_POLICY, seen[0])
                self.assertNotIn(WRITTEN_POLICY if enabled else VOICE_POLICY, seen[0])

    def test_spoken_abbreviation_is_expanded_in_tts_and_synchronized_caption(self):
        tts = StreamingTTS()
        events = run_pipeline('stream-input', tts,
                              pieces=['Use a feature (e.g., temperature).'], immediate=True)
        spoken = tts.requests[0][0]
        caption = next(event['text'] for event in events if event['type'] == 'audio_segment_start')
        self.assertEqual(spoken, 'Use a feature (for example, temperature). ')
        self.assertEqual(caption, spoken)
        self.assertEqual(''.join(event['text'] for event in events if event['type'] == 'llm_chunk'),
                         'Use a feature (e.g., temperature).')
    def test_gpu_keeps_first_fragment_fast_and_joins_queued_incomplete_phrases(self):
        class GpuTTS(StreamingTTS):
            cfg = types.SimpleNamespace(mode='streaming')
            _server_backend = 'cuda'
            def stream_text(self, events, **kwargs):
                events = list(events)
                self.requests.append([event.text for event in events])
                if len(self.requests) == 1:
                    time.sleep(.15)  # let the LLM producer queue following fragments
                yield np.zeros((24, 1), dtype=np.float32), 24000
        tts = GpuTTS()
        pieces = ['First sentence.', 'A decision tree', 'learns rules', 'from data.', 'Next sentence.']
        events = run_pipeline('stream-input', tts, pieces=pieces, immediate=True)
        spoken = [part[0].strip() for part in tts.requests]
        self.assertEqual(spoken, ['First sentence.', 'A decision tree learns rules from data.', 'Next sentence.'])
        segments = [e['text'].strip() for e in events if e['type'] == 'audio_segment_start']
        self.assertEqual(segments, spoken)

    def test_short_cuda_prebuffer_is_carried_to_browser(self):
        class PrebufferedTTS(StreamingTTS):
            segment_prebuffer_seconds = .25
            segment_prebuffer_max_wait_ms = 300
            buffer_segment_playback = False
        events = run_pipeline('stream-input', PrebufferedTTS(), pieces=['Hello.'], immediate=True)
        start = next(event for event in events if event['type'] == 'audio_segment_start')
        self.assertTrue(start['buffer_until_complete'])
        self.assertEqual((start['buffer_min_seconds'], start['buffer_max_wait_ms']), (.25, 300))

    def test_cpu_fallback_stops_gpu_fragment_joining(self):
        class FallbackTTS(StreamingTTS):
            cfg = types.SimpleNamespace(mode='streaming')
            _server_backend = 'cuda'
            def stream_text(self, events, **kwargs):
                self.requests.append([event.text for event in events])
                if len(self.requests) == 1:
                    self._server_backend = 'cpu'
                    time.sleep(.15)
                yield np.zeros((24, 1), dtype=np.float32), 24000
        tts = FallbackTTS()
        run_pipeline('stream-input', tts, pieces=['First.', 'A tree', 'learns rules', 'from data.'], immediate=True)
        self.assertEqual([request[0].strip() for request in tts.requests],
                         ['First.', 'A tree', 'learns rules', 'from data.'])

    def test_length_limit_finishes_queued_speech_and_marks_evaluation_incomplete(self):
        class LimitedProvider:
            def stream(self, _prompt):
                yield 'First.'
                yield 'tail'
                raise GenerationLengthLimitError('Remote model generation ended: length')
        tts = StreamingTTS()
        offered = []
        events = run_pipeline('stream-input', tts, llm=LimitedProvider(), immediate=True,
                              evaluation_sink=lambda candidate, status: offered.append((candidate, status)))
        event_types = [event['type'] for event in events]
        self.assertIn('generation_truncated', event_types)
        self.assertIn('audio_done', event_types)
        self.assertNotIn('audio_stop', event_types)
        self.assertEqual([request[0].strip() for request in tts.requests], ['First.', 'Final tail.'])
        self.assertEqual(len(offered), 1)
        self.assertFalse(offered[0][0].generation_completed)
        self.assertEqual(offered[0][1], 'truncated')

    def test_length_limit_finishes_text_only_turn_as_partial(self):
        class LimitedProvider:
            def stream(self, _prompt):
                yield 'Partial answer.'
                raise GenerationLengthLimitError('Remote model generation ended: length')
        events = run_pipeline('stream-input', None, enabled=False, llm=LimitedProvider())
        self.assertEqual(next(event['text'] for event in events if event['type'] == 'text_complete'), 'Partial answer.')
        self.assertIn('generation_truncated', [event['type'] for event in events])
        self.assertNotIn('text_interrupted', [event['type'] for event in events])

    def test_buffered_qwen_uses_shorter_complete_phrases_without_losing_words(self):
        class BufferedQwen(StreamingTTS):
            buffer_segment_playback = True
        text = ('A decision tree learns rules from examples. ' + ' '.join(['feature'] * 80) + '.')
        tts = BufferedQwen()
        run_pipeline('stream-input', tts, pieces=[text], chunker=ProsodyChunker,
                     args_overrides={'tts_backend': 'qwen3'})
        phrases = [request[0].strip() for request in tts.requests if request and request[0].strip()]
        self.assertEqual(' '.join(phrases), text)
        self.assertGreater(len(phrases), 3)
        self.assertLessEqual(max(map(len, phrases)), 118)  # may exceed a limit by one whole word

    def test_unbuffered_qwen_keeps_the_existing_phrase_profile(self):
        class UnbufferedQwen(StreamingTTS):
            buffer_segment_playback = False
        text = 'A decision tree learns rules from examples. ' + ' '.join(['feature'] * 80) + '.'
        tts = UnbufferedQwen()
        run_pipeline('stream-input', tts, pieces=[text], chunker=ProsodyChunker,
                     args_overrides={'tts_backend': 'qwen3'})
        phrases = [request[0].strip() for request in tts.requests if request and request[0].strip()]
        self.assertEqual(' '.join(phrases), text)
        self.assertGreater(max(map(len, phrases)), 118)

    def test_qwen_cuda_keeps_first_phrase_fast_and_gives_later_phrases_more_context(self):
        observed = []
        class CaptureChunker(ProsodyChunker):
            def __init__(self, config):
                observed.append(config)
                super().__init__(config)
        class CudaQwen(StreamingTTS):
            cfg = types.SimpleNamespace(mode='streaming')
            _server_backend = 'cuda'
            buffer_segment_playback = False
        text = ('A decision tree learns rules. '
                'It starts with a useful question about the data, then follows one of the resulting branches '
                'until it reaches a prediction. What question might separate spam emails?')
        tts = CudaQwen()
        run_pipeline('stream-input', tts, pieces=[text], chunker=CaptureChunker,
                     args_overrides={'tts_backend': 'qwen3'})
        phrases = [request[0].strip() for request in tts.requests if request and request[0].strip()]
        self.assertEqual(phrases[0], 'A decision tree learns rules.')
        self.assertEqual(' '.join(phrases), text)
        self.assertEqual(observed[0].first_min_sentence_chars, 28)
        self.assertEqual(observed[0].min_comma_chars, 95)

    def test_slow_models_begin_with_a_short_complete_sentence(self):
        class BufferedTTS(StreamingTTS):
            buffer_segment_playback = True
        text = 'It splits observations. The next sentence adds more detail about this idea.'
        for model in ('chatterbox', 'chatterbox_stream', 'voxtral'):
            with self.subTest(model=model):
                tts = BufferedTTS()
                run_pipeline('stream-input', tts, pieces=[text], chunker=ProsodyChunker,
                             args_overrides={'tts_backend': model})
                phrases = [request[0].strip() for request in tts.requests if request]
                self.assertEqual(phrases[0], 'It splits observations.')
                self.assertEqual(' '.join(phrases), text)

    def test_tts_wall_time_excludes_waiting_for_the_first_llm_token(self):
        class DelayedLLM:
            def stream(self, _prompt):
                time.sleep(.25)
                yield 'First sentence.'
        events = run_pipeline('stream-input', StreamingTTS(), llm=DelayedLLM(), immediate=True)
        metrics = [event['data'] for event in events if event['type'] == 'metrics' and 'ttsTotal' in event.get('data', {})][-1]
        self.assertGreaterEqual(metrics['llmTotal'], .2)
        self.assertLess(metrics['ttsTotal'], .15)

    def test_acoustic_word_events_are_emitted_for_buffered_cpu_audio(self):
        aligned = threading.Event()
        class Tracker:
            def __init__(self, text): self.text = text
            def update(self, *_args, **_kwargs):
                return [{'text': self.text, 'start': 0., 'end': .4}]
        class Model:
            def start(self, text): return Tracker(text)
        class BufferedTTS:
            buffer_segment_playback = True
            def supports_streaming_input(self): return True
            def stream_text(self, _events, **_kwargs):
                yield np.zeros((6000, 1), dtype=np.float32), 24000
                yield np.zeros((6000, 1), dtype=np.float32), 24000
        def observe(event, _playback):
            if event['type'] == 'audio_words': aligned.set()
        events = run_pipeline('stream-input', BufferedTTS(), pieces=['Hello world.'],
                              immediate=True, caption_mode='acoustic',
                              streaming_caption_model=Model(), callback=observe)
        self.assertTrue(aligned.wait(2), 'word alignment did not finish')
        start = next(event for event in events if event['type'] == 'audio_segment_start')
        self.assertEqual((start['caption_mode'], start['buffer_until_complete']), ('acoustic', True))
        self.assertEqual(next(event for event in events if event['type'] == 'audio_words')['words'][0]['text'], 'Hello world. ')

    def test_cpu_buffer_flag_and_missing_aligner_preserve_audio_and_safe_text_order(self):
        class BufferedTTS(StreamingTTS):
            buffer_segment_playback = True
        events = run_pipeline('stream-input', BufferedTTS(), pieces=['Hello.'],
                              immediate=True, caption_mode='acoustic')
        start = next(event for event in events if event['type'] == 'audio_segment_start')
        self.assertTrue(start['buffer_until_complete'])
        self.assertEqual(start['caption_mode'], 'acoustic')
        self.assertEqual(sum(event['type'] == 'alignment_warning' for event in events), 1)
        self.assertEqual(sum(event['type'] == 'audio_chunk' for event in events), 2)
        self.assertIn('audio_segment_end', [event['type'] for event in events])

    def test_browser_console_does_not_print_answer_before_speech(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            run_pipeline('stream-input', StreamingTTS(), pieces=['Do not reveal this.'])
        self.assertNotIn('Do not reveal this.', output.getvalue())

    def test_streaming_audio_is_aligned_before_word_timed_playback(self):
        seen = []
        def align(text, audio, sample_rate):
            seen.append((text, len(audio), sample_rate))
            return [{'text': text, 'start': 0.0, 'end': .1}]
        class AudioTTS:
            def supports_streaming_input(self): return True
            def stream_text(self, _events, **_kwargs):
                yield np.zeros((2400, 1), dtype=np.float32), 24000
                yield np.zeros((2400, 1), dtype=np.float32), 24000
        events = run_pipeline('stream-input', AudioTTS(), pieces=['Hello.'], word_aligner=align)
        packets = [e for e in events if e['type'] == 'audio_chunk']
        self.assertEqual(seen, [('Hello. ', 4800, 24000)])
        self.assertEqual(len(packets), 1)
        self.assertEqual(packets[0]['word_timings'], [{'text': 'Hello. ', 'start': 0.0, 'end': .1}])

    def test_chunked_audio_is_aligned_before_sending(self):
        class AudioTTS:
            def synthesize(self, **_kwargs): return np.zeros((4800, 1), dtype=np.float32), 24000
        events = run_pipeline('stream-chunked', AudioTTS(), pieces=['Hello.'],
                              word_aligner=lambda text, audio, sample_rate: [
                                  {'text': text + ' ', 'start': 0.0, 'end': .1}])
        packet = next(e for e in events if e['type'] == 'audio_chunk')
        self.assertEqual(packet['word_timings'][0]['text'], packet['text'])

    def test_interruption_during_alignment_does_not_send_audio(self):
        holder = {}
        def observe(event, playback):
            holder['playback'] = playback
        def align(text, audio, sample_rate):
            holder['playback'].interrupted.set()
            return [{'text': text, 'start': 0.0, 'end': 0.1}]
        events = run_pipeline('stream-input', StreamingTTS(), pieces=['Hello.'],
                              callback=observe, word_aligner=align)
        self.assertNotIn('audio_chunk', [event['type'] for event in events])
        self.assertIn('audio_stop', [event['type'] for event in events])
        self.assertNotIn('audio_done', [event['type'] for event in events])

    def test_alignment_failure_stops_speech_instead_of_showing_a_segment(self):
        def fail(*_args):
            raise RuntimeError('alignment failed')
        with self.assertRaisesRegex(RuntimeError, 'alignment failed') as raised:
            run_pipeline('stream-input', StreamingTTS(), pieces=['Hello.'], word_aligner=fail)
        event_types = [event['type'] for event in raised.exception.events]
        self.assertNotIn('audio_chunk', event_types)
        self.assertIn('audio_stop', event_types)
        self.assertNotIn('audio_done', event_types)

    def test_known_alignment_failure_preserves_audio_and_displays_text_afterwards(self):
        def fail(*_args):
            raise WordAlignmentError('cannot align this segment')
        events = run_pipeline('stream-input', StreamingTTS(), pieces=['Hello.'], word_aligner=fail)
        delivery = [event for event in events if event['type'] in {'audio_chunk', 'audio_text', 'alignment_warning'}]
        self.assertEqual([event['type'] for event in delivery], ['alignment_warning', 'audio_chunk', 'audio_text'])
        self.assertIsNone(delivery[1]['text'])
        self.assertEqual(delivery[2]['text'], 'Hello. ')
        self.assertIn('audio_done', [event['type'] for event in events])

    def test_alignment_error_on_formula_does_not_drop_later_speech(self):
        def align(text, audio, sr):
            if text.startswith('The entropy formula'):
                raise WordAlignmentError('token mismatch')
            return [{'text': text, 'start': 0., 'end': 0.}]
        events = run_pipeline('stream-input', StreamingTTS(),
                              pieces=['Entropy is uncertainty.', 'The entropy formula is minus p log p.', 'A fair coin has high entropy.'],
                              word_aligner=align)
        ordered = [e for e in events if e['type'] in {'audio_chunk', 'audio_text'}]
        self.assertEqual([e.get('text') for e in ordered],
                         ['Entropy is uncertainty. ', None, 'The entropy formula is minus p log p. ', 'A fair coin has high entropy. '])
        self.assertIn('audio_done', [e['type'] for e in events])

    def test_chunked_engine_also_falls_back_after_alignment_error(self):
        def fail(*_args):
            raise WordAlignmentError('timing unavailable')
        events = run_pipeline('stream-chunked', ChunkedTTS(), pieces=['Hello.'], word_aligner=fail)
        delivery = [e for e in events if e['type'] in {'audio_chunk', 'audio_text', 'alignment_warning'}]
        self.assertEqual([e['type'] for e in delivery], ['alignment_warning', 'audio_chunk', 'audio_text'])
        self.assertIsNone(delivery[1]['text'])
        self.assertEqual(delivery[2]['text'], 'Hello. ')
        self.assertIn('audio_done', [e['type'] for e in events])

    def test_web_config_routes_each_supported_engine_to_its_synthesis_api(self):
        source = (Path(__file__).resolve().parents[2] / 'frontend_api.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {'safe_int', 'build_pipeline_args'}]
        module = ast.Module(body=functions, type_ignores=[])
        env = {
            'os': os,
            'SimpleNamespace': types.SimpleNamespace,
            'DEFAULT_LLM_MODEL': 'test', 'REMOTE_MODEL_URLS': {'test': 'http://test'},
            'RAG_TOP_K': 2, 'TEACHING_STYLE': 'socratic', 'TTS_BACKEND_NAME': 'kokoro',
            'STT_BACKEND_NAME': 'faster-whisper', 'ENABLE_RAG': False,
            'QWEN3_TTS_SPEAKER': 'Aiden', 'QWEN3_TTS_SPEAKERS': ['Aiden'],
            'QWEN3_TTS_LANGUAGE': 'en', 'QWEN3_TTS_LANGUAGES': ['en'],
            'speech_models': lambda: {key: None for key in ('kokoro', 'chatterbox', 'chatterbox_stream', 'qwen3', 'voxtral')},
        }
        exec(compile(ast.fix_missing_locations(module), '<web-config>', 'exec'), env)
        from unittest.mock import patch
        with patch.dict(os.environ, {}, clear=True):
            for name in ('kokoro', 'chatterbox', 'chatterbox_stream', 'qwen3', 'voxtral'):
                self.assertEqual(env['build_pipeline_args']({'tts_backend': name}).audio_cpp_captions, 'acoustic')
        for backend, mode in [('kokoro', 'stream-input'), ('chatterbox', 'stream-input'),
                              ('chatterbox_stream', 'stream-input'), ('qwen3', 'stream-input'),
                              ('voxtral', 'stream-input')]:
            with self.subTest(backend=backend):
                self.assertEqual(env['build_pipeline_args']({'tts_backend': backend}).mode, mode)

        for caption_mode, immediate in [('segment', True), ('acoustic', True), ('whisper', False)]:
            with self.subTest(caption_mode=caption_mode), patch.dict(os.environ, {'AUDIOCPP_CAPTIONS': caption_mode}):
                result = env['build_pipeline_args']({'tts_backend': 'kokoro'})
                self.assertEqual(result.stream_audio_immediately, immediate)
                self.assertEqual(result.audio_cpp_captions, caption_mode)
        with self.assertRaisesRegex(ValueError, 'Unknown TTS model'):
            env['build_pipeline_args']({'tts_backend': 'audio_cpp'})

    def test_configuration_error_is_reported_without_closing_websocket(self):
        import asyncio
        source = (Path(__file__).resolve().parents[2] / 'frontend_api.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        function = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                        and node.name == 'apply_config_or_report')
        env = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                     '<config-error>', 'exec'), env)
        messages = []
        async def send(value): messages.append(value)
        def fail(_): raise RuntimeError('audio.cpp is offline')
        self.assertFalse(asyncio.run(env['apply_config_or_report']({}, fail, send)))
        self.assertEqual(messages[0]['type'], 'error')
        self.assertIn('audio.cpp is offline', messages[0]['message'])
        self.assertTrue(asyncio.run(env['apply_config_or_report']({}, lambda _: None, send)))

    def test_streaming_tts_tags_only_first_audio_packet_for_each_segment(self):
        tts = StreamingTTS()
        events = run_pipeline('stream-input', tts)
        delivery = [e for e in events if e['type'] in ('audio_chunk', 'audio_text')]
        self.assertEqual([e.get('text') for e in delivery], [
            'First. ', None, '😊 ', 'Again. ', None, 'Again. ', None, 'Final tail. ', None,
        ])
        self.assertEqual(tts.requests, [['First. '], ['Again. '], ['Again. '], ['Final tail. ']])
        self.assertTrue(all(e['turn_id'] == 'turn-1' for e in delivery))
        types_seen = [e['type'] for e in events]
        self.assertGreater(types_seen.index('audio_done'), max(
            i for i, event in enumerate(events) if event['type'] in ('audio_chunk', 'audio_text')
        ))

    def test_chunked_tts_preserves_text_only_and_final_segments_in_audio_order(self):
        tts = ChunkedTTS()
        events = run_pipeline('stream-chunked', tts)
        delivery = [e for e in events if e['type'] in ('audio_chunk', 'audio_text')]
        self.assertEqual([e.get('text') for e in delivery],
                         ['First. ', '😊 ', 'Again. ', 'Again. ', 'Final tail. '])
        self.assertEqual(tts.requests, ['First.', 'Again.', 'Again.', 'Final tail.'])
        self.assertTrue(all(e['turn_id'] == 'turn-1' for e in delivery))

    def test_text_only_mode_keeps_immediate_turn_identified_llm_stream(self):
        events = run_pipeline('stream-chunked', None, enabled=False, pieces=['A ', 'short answer.'])
        chunks = [e for e in events if e['type'] == 'llm_chunk']
        self.assertEqual([e['text'] for e in chunks], ['A ', 'short answer.'])
        self.assertTrue(all(e['turn_id'] == 'turn-1' for e in chunks))
        self.assertNotIn('audio_chunk', [e['type'] for e in events])
        self.assertIn('text_complete', [e['type'] for e in events])

    def test_no_audio_fails_instead_of_falsely_completing_a_spoken_turn(self):
        with self.assertRaisesRegex(RuntimeError, 'Streaming TTS synthesis failed') as caught:
            run_pipeline('stream-input', StreamingTTS(empty=True), pieces=['Hello.'])
        self.assertIn('no audio', str(caught.exception.__cause__))
        self.assertIn('audio_stop', [e['type'] for e in caught.exception.events])
        self.assertNotIn('audio_done', [e['type'] for e in caught.exception.events])

    def test_empty_synthesized_buffer_does_not_complete_a_spoken_turn(self):
        class EmptyTTS:
            def synthesize(self, **_kwargs):
                return [], 24000

        with self.assertRaisesRegex(RuntimeError, 'TTS synthesis failed') as caught:
            run_pipeline('stream-chunked', EmptyTTS(), pieces=['Hello.'])
        self.assertIn('audio_stop', [e['type'] for e in caught.exception.events])
        self.assertNotIn('audio_done', [e['type'] for e in caught.exception.events])

    def test_interruption_stops_remaining_audio_and_segments(self):
        def stop_after_first(event, playback):
            if event['type'] == 'audio_chunk':
                playback.interrupted.set()
        events = run_pipeline('stream-input', StreamingTTS(), callback=stop_after_first)
        delivery = [e for e in events if e['type'] in ('audio_chunk', 'audio_text')]
        self.assertEqual([e['text'] for e in delivery], ['First. '])
        self.assertIn('audio_stop', [e['type'] for e in events])
        self.assertNotIn('audio_done', [e['type'] for e in events])


if __name__ == '__main__':
    unittest.main()
