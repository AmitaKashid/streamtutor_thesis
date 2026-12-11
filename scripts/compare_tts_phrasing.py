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
from tts.audio_cpp_catalog import speech_models
from tts.audio_cpp_factory import build_audio_cpp_engine
from tts.base_engine import StreamingTextChunk
from tts.breeze_voice import BreezeVoiceStore


# Only fixed, non-user content is written to the evaluation directory.
FRAGMENTS = (
    'A decision tree is a useful model. ',
    'It learns rules ',
    'from examples ',
    'and uses them to make predictions. ',
    'Each branch represents ',
    'a choice along the way.',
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
    args = parser.parse_args(argv)
    variants = build_variants()
    engine = build_audio_cpp_engine(args.model)
    engine.cfg = replace(engine.cfg, base_url=args.url.rstrip('/'))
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
    order = ['split', 'joined']
    random.Random(args.seed).shuffle(order)
    destination = Path(tempfile.mkdtemp(prefix='streamtutor-speech-comparison-'))
    results = {}
    for label, variant in zip(('A', 'B'), order):
        path = destination / f'sample-{label}.wav'
        print(f'[SAMPLE {label}] Synthesizing {args.model}...', flush=True)
        stats = render(engine, variants[variant], path)
        results[label] = {'variant': variant, 'file': path.name, **stats}
        print(f'[SAMPLE {label}] {stats["audio_s"]:.2f}s audio; synthesis {stats["synthesis_s"]:.2f}s; RTF {stats["rtf"]:.2f}.', flush=True)
    manifest = {'model': args.model, 'server': engine.cfg.base_url, 'backend': engine._server_backend,
                'sample_rate': engine.cfg.sample_rate, 'voice': engine.cfg.voice or '(server/reference)',
                'text': ''.join(FRAGMENTS), 'results': results,
                'note': 'WAVs contain concatenated synthesis, not browser gaps or end-to-end latency.'}
    (destination / 'comparison-key.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'[DONE] Listen to sample-A.wav and sample-B.wav in {destination}', flush=True)
    print('Rate phrasing, robotic tone and pronunciation before opening comparison-key.json.', flush=True)
    print('These files do not measure browser underruns or end-to-end response latency.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
