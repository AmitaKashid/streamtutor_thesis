r"""Verify audio.cpp model format and stream a short speech sample.

Run from the repository root, after starting the audio.cpp server:
    .venv\Scripts\python.exe scripts\probe_audio_cpp.py --output "%TEMP%\streamtutor-audiocpp.wav"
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts.audio_cpp_catalog import speech_models
from tts.audio_cpp_factory import build_audio_cpp_engine
from tts.base_engine import StreamingTextChunk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="A decision tree splits data into smaller groups to make a prediction.")
    parser.add_argument("--model", choices=list(speech_models()), default="kokoro", help="Visible speech-model id")
    parser.add_argument("--output", type=Path, help="Optional location for the streamed mono WAV")
    args = parser.parse_args()
    engine = build_audio_cpp_engine(args.model)
    cfg = engine.cfg
    engine.load()
    print(f"Selection: {args.model}; server: {cfg.base_url}; model: {cfg.model}; mode: {cfg.mode}; voice: {cfg.voice or '(server default)'}")

    # SSE events contain raw PCM with no format metadata. The same configured
    # streaming model also returns a WAV when stream_format is omitted.
    payload = engine._payload(args.text, None)
    payload.pop("stream_format", None)
    payload["response_format"] = "wav"
    with httpx.Client(timeout=cfg.idle_timeout_s, trust_env=False) as client:
        response = client.post(f"{cfg.base_url}/v1/audio/speech", json=payload)
        response.raise_for_status()
    with wave.open(io.BytesIO(response.content), "rb") as wav:
        actual = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
    expected = (cfg.sample_rate, cfg.channels, 2)
    print(f"Model WAV format: {actual[0]} Hz, {actual[1]} channel(s), {actual[2] * 8}-bit PCM")
    if actual != expected:
        raise RuntimeError(f"Model output {actual} does not match configured (rate, channels, bytes/sample) {expected}. "
                           "Correct the model's sample_rate and channels in the catalog before starting StreamTutor.")

    started = time.perf_counter()
    first = None
    pieces = []
    for audio, sr in engine.stream_text([StreamingTextChunk(args.text, flush=True, is_final=True)]):
        if first is None:
            first = time.perf_counter() - started
        pieces.append(audio[:, 0])
    elapsed = time.perf_counter() - started
    if not pieces:
        raise RuntimeError("The stream produced no audio")
    samples = np.concatenate(pieces)
    duration = len(samples) / cfg.sample_rate
    print(f"Synthesis: {len(pieces)} chunk(s), {duration:.3f}s audio; "
          f"first chunk {first:.3f}s; total {elapsed:.3f}s; RTF {elapsed / duration:.3f}")
    print("The format check warmed the model; these are local probe timings, not end-to-end tutor latency.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(args.output), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(cfg.sample_rate)
            wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
