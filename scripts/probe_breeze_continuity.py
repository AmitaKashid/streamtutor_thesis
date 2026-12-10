r"""Measure two consecutive Breeze phrases with a turn-local voice reference.

Run after starting a Breeze server and set AUDIOCPP_BREEZE2_BASE_URL to it.
The WAV-format check warms the model; the reported timings are local, not
browser or end-to-end tutoring latency.
"""
from __future__ import annotations

import argparse
import io
import sys
import time
import wave
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tts.audio_cpp_factory import build_audio_cpp_engine
from tts.base_engine import StreamingTextChunk

PHRASES = (
    'A decision tree asks a question about the data.',
    'It then follows a branch until it reaches a prediction.',
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Save the combined test as a WAV file')
    args = parser.parse_args()
    engine = build_audio_cpp_engine('breeze2').for_request()
    engine.load()
    print(f'Selection: breeze2; server: {engine.cfg.base_url}; model: {engine.cfg.model}; mode: {engine.cfg.mode}', flush=True)
    payload = engine._payload('Hello there.', None)
    payload.pop('stream_format', None)
    payload['response_format'] = 'wav'
    with httpx.Client(timeout=engine.cfg.idle_timeout_s, trust_env=False) as client:
        response = client.post(f'{engine.cfg.base_url}/v1/audio/speech', json=payload)
        response.raise_for_status()
    with wave.open(io.BytesIO(response.content), 'rb') as wav:
        actual = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
    expected = (engine.cfg.sample_rate, engine.cfg.channels, 2)
    if actual != expected:
        raise RuntimeError(f'Unexpected Breeze WAV format {actual}; expected {expected}.')
    print(f'Model WAV format: {actual[0]} Hz, {actual[1]} channel(s), 16-bit PCM', flush=True)

    all_samples = []
    for index, phrase in enumerate(PHRASES, 1):
        start = time.perf_counter()
        first = None
        chunks = []
        for audio, rate in engine.stream_text([StreamingTextChunk(phrase, flush=True, is_final=True)]):
            if rate != engine.cfg.sample_rate:
                raise RuntimeError('Breeze changed sample rate during synthesis.')
            if first is None:
                first = time.perf_counter() - start
            chunks.append(audio[:, 0])
        elapsed = time.perf_counter() - start
        if not chunks:
            raise RuntimeError(f'Breeze returned no audio for phrase {index}.')
        samples = np.concatenate(chunks)
        duration = len(samples) / engine.cfg.sample_rate
        all_samples.append(samples)
        print(f'Phrase {index}: {len(chunks)} chunk(s), {duration:.3f}s audio; '
              f'first chunk {first:.3f}s; total {elapsed:.3f}s; RTF {elapsed / duration:.3f}', flush=True)
        if index == 1 and engine._breeze_reference is None:
            raise RuntimeError('The first phrase was too short or too long to establish a voice reference.')
        if index == 1:
            print('Voice reference created from the first complete phrase.', flush=True)
    print('The second phrase used that same reference. Listen to the WAV to assess voice and quality.', flush=True)
    print('The format check warmed the model; these are local probe timings, not end-to-end tutor latency.', flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        combined = np.concatenate(all_samples)
        with wave.open(str(args.output), 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(engine.cfg.sample_rate)
            wav.writeframes(np.clip(np.rint(combined * 32768.0), -32768, 32767).astype('<i2').tobytes())
        print(f'Saved: {args.output}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
