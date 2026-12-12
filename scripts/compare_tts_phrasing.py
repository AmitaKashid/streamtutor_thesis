r"""Create a blinded comparison of short fragments and joined phrases.

Run only while the tutor is idle. This makes actual requests to the specified
audio.cpp server; it neither stops other services nor changes model presets.
For example, after Breeze is selected and prepared in the running tutor:
    .venv\Scripts\python.exe scripts\compare_tts_phrasing.py --model breeze2

The saved WAVs compare the synthetic speech, not audible browser latency.
"""
from __future__ import annotations

import argparse
import json
import queue
import random
import sys
import tempfile
import time
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.llmcli.common.speech_batching import join_ready_fragments
from llm.llmcli.common.prosody_chunker import ProsodyChunker, ProsodyChunkerConfig
from tts.audio_cpp_catalog import speech_models
from tts.audio_cpp_factory import build_audio_cpp_engine
from tts.base_engine import StreamingTextChunk
from tts.breeze_voice import BreezeVoiceStore
from tts.qwen3_voices import QWEN3_TTS_SPEAKERS


# Only fixed, non-user content is written to the evaluation directory.
FRAGMENTS = (
    'A decision tree is a useful model. ',
    'It learns rules ',
    'from examples ',
    'and uses them to make predictions. ',
    'Each branch represents ',
    'a choice along the way.',
)
QWEN_POLICY_TEXT = (
    'A decision tree learns rules from examples. '
    'For example, the model asks questions to split a group of training examples, '
    'then each branch may lead to a different prediction. '
    'What question might help separate spam from other emails?'
)


def build_variants():
    events = [StreamingTextChunk(text, flush=True, is_final=i == len(FRAGMENTS) - 1)
              for i, text in enumerate(FRAGMENTS)]
    source = queue.Queue()
    for event in events[1:]:
        source.put((event, 0.0))
    joined = [events[0]]  # Preserve the same fast first segment as the tutor.
    pending = None
    while pending is not None or not source.empty():
        if pending is None:
            item = source.get_nowait()
        else:
            item, pending = pending, None
        item, pending = join_ready_fragments(item, source)
        joined.append(item[0])
    if ''.join(event.text for event in events) != ''.join(event.text for event in joined):
        raise RuntimeError('Comparison variants do not contain identical text')
    return {'split': events, 'joined': joined}


def build_qwen_policy_variants():
    """Compare old/new CUDA punctuation thresholds with the same first phrase.

    All text arrives at once. Live LLM token timing and browser playback can
    change real segment boundaries and gaps; these WAVs cannot measure them.
    """
    def segments(min_sentence, min_comma):
        cfg = ProsodyChunkerConfig(
            first_target_chars=55, later_target_chars=180,
            min_sentence_chars=min_sentence, min_comma_chars=min_comma,
            first_min_sentence_chars=28, first_min_comma_chars=50,
            second_target_chars=110, second_max_chars=150, max_chars=220,
            max_wait_s=1000.,
        )
        chunker = ProsodyChunker(cfg)
        parts = list(chunker.feed([QWEN_POLICY_TEXT]))
        tail = chunker.flush()
        if tail:
            parts.append(tail)
        if ' '.join(parts) != QWEN_POLICY_TEXT:
            raise RuntimeError('Policy comparison changed the spoken text')
        return [StreamingTextChunk(text + ' ', flush=True, is_final=i == len(parts) - 1)
                for i, text in enumerate(parts)]

    variants = {'previous_thresholds': segments(45, 60), 'candidate_thresholds': segments(75, 95)}
    if variants['previous_thresholds'][0].text != variants['candidate_thresholds'][0].text:
        raise RuntimeError('Policy comparison did not preserve the first phrase')
    return variants


def build_qwen_voice_variants(first_voice, second_voice):
    """Use exactly the same segmented text for two built-in Qwen speakers."""
    if first_voice == second_voice:
        raise ValueError('Choose two different voices for a voice comparison')
    segments = build_qwen_policy_variants()['candidate_thresholds']
    return {first_voice: segments, second_voice: segments}


def render(engine, segments, output):
    request = engine.for_request()
    started = time.perf_counter()
    first_s = None
    pcm_parts = []
    total_frames = 0
    for event in segments:
        for audio, rate in request.stream_text([event]):
            if rate != engine.cfg.sample_rate:
                raise RuntimeError('Model sample rate changed during the comparison')
            if first_s is None:
                first_s = time.perf_counter() - started
            total_frames += len(audio)
            if total_frames > 60 * engine.cfg.sample_rate:
                raise RuntimeError('Comparison exceeded the 60-second audio limit')
            pcm_parts.append(np.asarray(audio, dtype=np.float32)[:, 0])
    elapsed = time.perf_counter() - started
    if not pcm_parts:
        raise RuntimeError('The model returned no audio')
    pcm = np.concatenate(pcm_parts)
    if not np.all(np.isfinite(pcm)):
        raise RuntimeError('The model returned invalid audio')
    with wave.open(str(output), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(engine.cfg.sample_rate)
        wav.writeframes(np.clip(np.rint(pcm * 32768.0), -32768, 32767).astype('<i2').tobytes())
    duration = len(pcm) / engine.cfg.sample_rate
    return {'segments': len(segments), 'first_chunk_s': round(first_s, 3),
            'synthesis_s': round(elapsed, 3), 'audio_s': round(duration, 3),
            'rtf': round(elapsed / duration, 3)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=list(speech_models()), default='breeze2')
    parser.add_argument('--url', default='http://127.0.0.1:8098',
                        help='audio.cpp server for this model (default: CUDA server on 8098)')
    parser.add_argument('--seed', type=int, default=5, help='Randomize A/B labels and order reproducibly')
    parser.add_argument('--voice', choices=QWEN3_TTS_SPEAKERS,
                        help='Qwen speaker to compare (defaults to the catalog voice)')
    parser.add_argument('--second-voice', choices=QWEN3_TTS_SPEAKERS,
                        help='Second Qwen speaker for a blinded qwen-voices comparison')
    parser.add_argument('--comparison', choices=('queued', 'qwen-policy', 'qwen-voices'), default='queued',
                        help='Compare queued phrases, Qwen punctuation thresholds, or two Qwen voices')
    args = parser.parse_args(argv)
    if args.comparison in ('qwen-policy', 'qwen-voices') and args.model != 'qwen3':
        parser.error('Qwen comparisons require --model qwen3')
    if (args.voice or args.second_voice) and args.model != 'qwen3':
        parser.error('Voice selection is only available for qwen3')
    if args.comparison == 'qwen-voices':
        if not args.voice or not args.second_voice or args.voice == args.second_voice:
            parser.error('qwen-voices requires two different --voice and --second-voice values')
        variants = build_qwen_voice_variants(args.voice, args.second_voice)
    elif args.second_voice:
        parser.error('--second-voice requires --comparison qwen-voices')
    else:
        variants = build_qwen_policy_variants() if args.comparison == 'qwen-policy' else build_variants()
    engine = build_audio_cpp_engine(args.model)
    engine.cfg = replace(engine.cfg, base_url=args.url.rstrip('/'))
    if args.voice:
        engine = engine.with_voice(args.voice, 'en')
    if args.model == 'breeze2':
        engine.use_breeze_voice_store(BreezeVoiceStore())
    engine.load()
    if not engine.prepare_breeze_voice():
        raise RuntimeError('The Breeze voice could not be prepared')
    # Warm model and voice before both samples. No conversation is accessed.
    print('[WARM] Preparing the selected model. Keep the tutor idle.', flush=True)
    warm = list(engine.for_request().stream_text([StreamingTextChunk('Hello there.', flush=True, is_final=True)]))
    if not warm:
        raise RuntimeError('The warmup returned no audio')
    order = list(variants)
    random.Random(args.seed).shuffle(order)
    destination = Path(tempfile.mkdtemp(prefix='streamtutor-speech-comparison-'))
    results = {}
    for label, variant in zip(('A', 'B'), order):
        path = destination / f'sample-{label}.wav'
        print(f'[SAMPLE {label}] Synthesizing {args.model}...', flush=True)
        candidate = engine.with_voice(variant, 'en') if args.comparison == 'qwen-voices' else engine
        stats = render(candidate, variants[variant], path)
        results[label] = {'variant': variant, 'file': path.name, **stats}
        print(f'[SAMPLE {label}] {stats["audio_s"]:.2f}s audio; synthesis {stats["synthesis_s"]:.2f}s; RTF {stats["rtf"]:.2f}.', flush=True)
    text = ''.join(FRAGMENTS) if args.comparison == 'queued' else QWEN_POLICY_TEXT
    manifest = {'model': args.model, 'server': engine.cfg.base_url, 'backend': engine._server_backend,
                'sample_rate': engine.cfg.sample_rate,
                'voice': '(see individual variants)' if args.comparison == 'qwen-voices' else engine.cfg.voice or '(server/reference)',
                'comparison': args.comparison, 'text': text, 'results': results,
                'note': 'Text is supplied all at once; WAVs do not include live LLM timing, browser gaps or end-to-end latency.'}
    (destination / 'comparison-key.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'[DONE] Listen to sample-A.wav and sample-B.wav in {destination}', flush=True)
    print('Rate phrasing, robotic tone and pronunciation before opening comparison-key.json.', flush=True)
    print('These files do not measure browser underruns or end-to-end response latency.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
