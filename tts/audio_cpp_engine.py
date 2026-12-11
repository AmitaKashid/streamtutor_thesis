"""Streaming audio.cpp adapter for StreamTutor's TTS engine interface.

audio.cpp streams signed little-endian PCM16 in SSE events. Its speech API
does not identify the sample rate or channel count in those events, so the
configured values must match the selected model's actual output.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import math
import os
import threading
import time
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import urlparse

import httpx
import numpy as np
import torch

from tts.base_engine import BaseTTSEngine, StreamingTextChunk
from tts.breeze_voice import REFERENCE_TEXT, BreezeVoiceStore


class _StreamCancelled(Exception):
    """The current turn was interrupted; no more audio should be emitted."""


class _ServerBusy(RuntimeError):
    """Admission failed because another synthesis is still using the server."""


_locks_guard = threading.Lock()
_server_locks: dict[str, threading.RLock] = {}


def _server_lock(base_url: str):
    # audio.cpp may have max_loaded_models=1. Sharing the admission lock
    # prevents two browser sessions from racing to switch resident models.
    with _locks_guard:
        # Reentrant so an idle-only preparation can reserve a server without
        # opening a race before its regular synthesis call acquires the lock.
        return _server_locks.setdefault(base_url.rstrip('/'), threading.RLock())


def _busy_error(message: str) -> bool:
    text = message.lower()
    return ('server_busy' in text or
            ('max_loaded_models' in text and 'every loaded model is busy' in text))


def _cuda_unavailable(exc: Exception) -> bool:
    """Only retry failures that indicate the CUDA server/device is unusable."""
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.RemoteProtocolError)):
        return True
    message = str(exc).casefold()
    return ('out of memory' in message or 'cuda_error_out_of_memory' in message
            or 'cuda malloc failed' in message
            or 'stream ended before audio and completion markers arrived' in message)


@dataclass(frozen=True)
class AudioCppConfig:
    base_url: str = "http://127.0.0.1:8097"
    model: str = "streamtutor-tts"
    voice: str = ""
    speed: float = 1.0
    sample_rate: int = 24000
    channels: int = 1
    family: str = ""
    task: str = "tts"
    mode: str = "streaming"
    playback_buffer: str = "auto"
    options: dict = field(default_factory=dict)
    connect_timeout_s: float = 5.0
    idle_timeout_s: float = 180.0
    busy_wait_s: float = 30.0

    def __post_init__(self):
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
            raise ValueError("AUDIOCPP_BASE_URL must be an HTTP(S) URL without a query or fragment")
        if parsed.username or parsed.password:
            raise ValueError("AUDIOCPP_BASE_URL must not contain credentials")
        if not self.model.strip():
            raise ValueError("AUDIOCPP_MODEL must not be empty")
        if not math.isfinite(self.speed) or not 0.5 <= self.speed <= 2.0:
            raise ValueError("Kokoro speech speed must be between 0.5 and 2.0")
        if self.speed != 1.0 and self.family != "kokoro_tts":
            raise ValueError("Speech speed is only configured for Kokoro")
        if not 1000 <= self.sample_rate <= 384000:
            raise ValueError("AUDIOCPP_SAMPLE_RATE must be between 1000 and 384000")
        if self.channels not in (1, 2):
            raise ValueError("AUDIOCPP_CHANNELS must be 1 (mono) or 2 (stereo)")
        if self.mode not in {"streaming", "offline"}:
            raise ValueError("audio.cpp mode must be streaming or offline")
        if self.playback_buffer not in {"auto", "segment", "immediate"}:
            raise ValueError("AUDIOCPP_PLAYBACK_BUFFER must be auto, segment or immediate")
        if self.task not in {"tts", "clon", "vdes"}:
            raise ValueError("audio.cpp model must have a speech task")
        if not isinstance(self.options, dict):
            raise ValueError("AUDIOCPP_OPTIONS_JSON must be a JSON object")
        if not all(math.isfinite(x) and x > 0 for x in (self.connect_timeout_s, self.idle_timeout_s)):
            raise ValueError("audio.cpp timeouts must be positive finite numbers")
        if not math.isfinite(self.busy_wait_s) or self.busy_wait_s < 0:
            raise ValueError("audio.cpp busy wait must be a non-negative finite number")

    @classmethod
    def from_env(cls) -> "AudioCppConfig":
        try:
            options = json.loads(os.getenv("AUDIOCPP_OPTIONS_JSON", "{}"))
            return cls(
                base_url=os.getenv("AUDIOCPP_BASE_URL", "http://127.0.0.1:8097").rstrip("/"),
                model=os.getenv("AUDIOCPP_MODEL", "streamtutor-tts"),
                voice=os.getenv("AUDIOCPP_VOICE", "").strip(),
                sample_rate=int(os.getenv("AUDIOCPP_SAMPLE_RATE", "24000")),
                channels=int(os.getenv("AUDIOCPP_CHANNELS", "1")),
                playback_buffer=os.getenv("AUDIOCPP_PLAYBACK_BUFFER", "auto").strip().lower(),
                options=options,
                connect_timeout_s=float(os.getenv("AUDIOCPP_CONNECT_TIMEOUT_S", "5")),
                idle_timeout_s=float(os.getenv("AUDIOCPP_IDLE_TIMEOUT_S", "180")),
                busy_wait_s=float(os.getenv("AUDIOCPP_BUSY_WAIT_S", "30")),
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid audio.cpp configuration: {exc}") from exc


class AudioCppEngine(BaseTTSEngine):
    """One audio.cpp request per segment, using the model's declared mode."""

    def __init__(self, cfg: AudioCppConfig | None = None, *, fallback_url: str | None = None):
        self.cfg = cfg or AudioCppConfig.from_env()
        self._fallback_url = fallback_url
        self._cancel_event = None
        self._server_backend = None
        # A request-local reference is only used by standalone engines that
        # have not been attached to the application's synthetic voice store.
        self._breeze_reference: tuple[str, str] | None = None
        self._breeze_voice_store: BreezeVoiceStore | None = None

    def for_request(self) -> "AudioCppEngine":
        # frontend_api caches engines across sessions; cancellation is per turn.
        result = AudioCppEngine(self.cfg, fallback_url=self._fallback_url)
        result._server_backend = self._server_backend
        result._breeze_voice_store = self._breeze_voice_store
        return result

    def with_voice(self, voice: str, language: str) -> "AudioCppEngine":
        """Create a request-local Qwen CustomVoice configuration."""
        result = AudioCppEngine(replace(self.cfg, voice=voice,
                                         options={**self.cfg.options, "language": language}),
                                fallback_url=self._fallback_url)
        result._server_backend = self._server_backend
        result._breeze_voice_store = self._breeze_voice_store
        return result

    def use_breeze_voice_store(self, store: BreezeVoiceStore) -> None:
        """Use a persistent synthetic identity across independent requests."""
        self._breeze_voice_store = store

    def prepare_breeze_voice(self) -> bool:
        """Create the fixed reference during idle preparation, if necessary.

        This must be called without holding a server lock: another request may
        already be creating the reference and itself need that lock.
        """
        if (self.cfg.family != "breeze_tts" or self.cfg.task != "tts"
                or self.cfg.voice or self._breeze_voice_store is None):
            return True
        if self._breeze_reference is not None:
            return True

        def build() -> bytes | None:
            print("[BREEZE] Creating a reusable synthetic tutor voice.", flush=True)
            pieces: list[np.ndarray] = []
            frames = 0
            for audio, rate in self._stream_segment_with_fallback(REFERENCE_TEXT, None):
                if self._cancelled():
                    return None
                frames += len(audio)
                if rate != 24000 or frames > 15 * 24000:
                    raise RuntimeError("Breeze generated an invalid voice reference")
                pieces.append(audio.copy())
            if self._cancelled():
                return None
            if not pieces:
                raise RuntimeError("Breeze generated no audio for the tutor voice")
            samples = np.concatenate(pieces, axis=0)[:, 0]
            pcm = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype('<i2').tobytes()
            output = io.BytesIO()
            with wave.open(output, 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(24000)
                wav.writeframes(pcm)
            return output.getvalue()

        self._breeze_reference = self._breeze_voice_store.get_or_create(build, self._cancelled)
        return self._breeze_reference is not None

    @property
    def buffer_segment_playback(self) -> bool:
        """Buffer CPU-generated segments in the browser to prevent intra-segment gaps."""
        if self.cfg.playback_buffer != "auto":
            return self.cfg.playback_buffer == "segment"
        return self._server_backend == "cpu"

    @property
    def segment_prebuffer_seconds(self) -> float | None:
        """Use a bounded audio lead to absorb ordinary streaming jitter."""
        if (self.cfg.playback_buffer == "auto" and self._server_backend == "cpu"
                and self.cfg.family == "kokoro_tts" and self.cfg.mode == "streaming"):
            return 0.6
        if (self.cfg.playback_buffer == "auto" and self._server_backend == "cuda"
                and self.cfg.mode == "streaming"):
            return 0.25
        return None

    @property
    def segment_prebuffer_max_wait_ms(self) -> int | None:
        # If audio arrives slowly, do not hold its first packet indefinitely.
        return 300 if (self.cfg.playback_buffer == "auto" and self._server_backend == "cuda"
                       and self.cfg.mode == "streaming") else None

    def set_cancel_event(self, event) -> None:
        self._cancel_event = event

    def _cancelled(self) -> bool:
        return self._cancel_event is not None and self._cancel_event.is_set()

    def load(self) -> None:
        """Verify server and model registration; this does not warm the model."""
        try:
            with httpx.Client(timeout=self.cfg.connect_timeout_s, trust_env=False) as client:
                health = client.get(f"{self.cfg.base_url}/health")
                health.raise_for_status()
                health_data = health.json()
                if health_data.get("status") != "ok":
                    raise RuntimeError("audio.cpp health endpoint did not report status=ok")
                response = client.get(f"{self.cfg.base_url}/v1/models")
                response.raise_for_status()
                models = response.json().get("data", [])
                entry = next((m for m in models if isinstance(m, dict) and m.get("id") == self.cfg.model), None)
                if entry is None:
                    raise RuntimeError(f"audio.cpp model {self.cfg.model!r} is not registered. Install and register it, then restart audio.cpp; see docs/audio-cpp-integration.md.")
                if entry.get("task") != self.cfg.task or entry.get("mode") != self.cfg.mode:
                    raise RuntimeError(f"audio.cpp model {self.cfg.model!r} must use task={self.cfg.task} and mode={self.cfg.mode}")
                if self.cfg.family and entry.get("family") != self.cfg.family:
                    raise RuntimeError(f"audio.cpp model {self.cfg.model!r} has family {entry.get('family')!r}; expected {self.cfg.family!r}")
                if self.cfg.speed != 1.0:
                    # Non-default speed is supported only when the installed
                    # model's own spec declares it. Never assume every TTS
                    # family or older Kokoro model accepts this control.
                    details = client.get(f"{self.cfg.base_url}/v1/models", params={"include_params": "true"})
                    details.raise_for_status()
                    item = next((m for m in details.json().get("data", [])
                                 if isinstance(m, dict) and m.get("id") == self.cfg.model), {})
                    params = item.get("params", [])
                    if not isinstance(params, list) or not any(isinstance(p, dict) and p.get("name") == "speed" for p in params):
                        raise RuntimeError("The installed Kokoro model does not declare speech speed support; set AUDIOCPP_KOKORO_SPEED=1 or install a compatible model.")
                backend = health_data.get("backend")
                self._server_backend = backend.strip().lower() if isinstance(backend, str) else None
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            raise RuntimeError(f"Cannot connect to or inspect audio.cpp at {self.cfg.base_url}: {exc}") from exc

    def supports_streaming_input(self) -> bool:
        return True

    async def _wait(self, awaitable, timeout: float):
        """Wait without blocking interruption while awaiting HTTP or SSE data."""
        task = asyncio.ensure_future(awaitable)
        started = asyncio.get_running_loop().time()
        try:
            while True:
                if self._cancelled():
                    raise _StreamCancelled()
                remaining = timeout - (asyncio.get_running_loop().time() - started)
                if remaining <= 0:
                    raise TimeoutError(f"audio.cpp sent no data for {timeout:g} seconds")
                done, _ = await asyncio.wait({task}, timeout=min(0.1, remaining))
                if done:
                    return task.result()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def _payload(self, text: str, voice_prompt: Path | None) -> dict:
        payload = {
            "model": self.cfg.model,
            "input": text,
            "response_format": "pcm" if self.cfg.mode == "streaming" else "wav",
        }
        if self.cfg.mode == "streaming":
            payload["stream_format"] = "sse"
        if self.cfg.speed != 1.0:
            payload["speed"] = self.cfg.speed
        if self.cfg.options:
            payload["options"] = dict(self.cfg.options)
        if voice_prompt is not None:
            path = Path(voice_prompt)
            if path.stat().st_size > 5 * 1024 * 1024:
                raise ValueError("audio.cpp voice reference WAV must be at most 5 MiB")
            data = path.read_bytes()
            if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                raise ValueError("audio.cpp voice reference must be a WAV file")
            payload["voice_ref"] = {"type": "base64", "data": base64.b64encode(data).decode("ascii")}
        elif self.cfg.voice:
            payload["voice"] = self.cfg.voice
        elif self._breeze_reference is not None:
            audio, reference_text = self._breeze_reference
            payload["voice_ref"] = {"type": "base64", "data": audio}
            payload.setdefault("options", {})["reference_text"] = reference_text
        return payload

    def _decode_audio(self, encoded: str) -> np.ndarray:
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError, binascii.Error) as exc:
            raise RuntimeError("audio.cpp returned invalid base64 audio") from exc
        if not raw or len(raw) % (2 * self.cfg.channels):
            raise RuntimeError("audio.cpp returned empty or incomplete PCM16 audio")
        frames = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, self.cfg.channels) / 32768.0
        # The speech pipeline and its word aligner expect mono.
        if self.cfg.channels == 2:
            frames = frames.mean(axis=1, keepdims=True)
        return frames

    async def _audio_events(self, text: str, voice_prompt: Path | None):
        payload = self._payload(text, voice_prompt)
        timeout = httpx.Timeout(connect=self.cfg.connect_timeout_s, read=None,
                                write=self.cfg.connect_timeout_s, pool=self.cfg.connect_timeout_s)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            stream = client.stream("POST", f"{self.cfg.base_url}/v1/audio/speech", json=payload,
                                   headers={"Accept": "text/event-stream" if self.cfg.mode == "streaming" else "audio/wav"})
            response = await self._wait(stream.__aenter__(), self.cfg.connect_timeout_s + self.cfg.idle_timeout_s)
            lines = None
            try:
                if response.status_code != 200:
                    body = await self._wait(response.aread(), self.cfg.idle_timeout_s)
                    detail = body.decode("utf-8", errors="replace")[:500]
                    if response.status_code == 503 and _busy_error(detail):
                        raise _ServerBusy(f"audio.cpp HTTP 503: {detail}")
                    raise RuntimeError(f"audio.cpp HTTP {response.status_code}: {detail}")
                if self.cfg.mode == "offline":
                    # Offline families produce one complete WAV per text segment.
                    # Bound response memory and remain interruptible during reads.
                    data = bytearray()
                    chunks = response.aiter_bytes().__aiter__()
                    try:
                        while True:
                            try:
                                chunk = await self._wait(chunks.__anext__(), self.cfg.idle_timeout_s)
                            except StopAsyncIteration:
                                break
                            data.extend(chunk)
                            if len(data) > 64 * 1024 * 1024:
                                raise RuntimeError("audio.cpp offline WAV exceeds the 64 MiB limit")
                    finally:
                        await chunks.aclose()
                    try:
                        with wave.open(io.BytesIO(data), "rb") as wav:
                            actual = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
                            expected = (self.cfg.sample_rate, self.cfg.channels, 2)
                            if actual != expected:
                                raise RuntimeError(f"audio.cpp WAV format {actual} does not match configured {expected}")
                            expected_bytes = wav.getnframes() * self.cfg.channels * 2
                            raw = wav.readframes(wav.getnframes())
                    except (wave.Error, EOFError) as exc:
                        raise RuntimeError("audio.cpp returned an invalid WAV") from exc
                    if not raw or len(raw) != expected_bytes or len(raw) % (2 * self.cfg.channels):
                        raise RuntimeError("audio.cpp returned empty or incomplete PCM16 audio")
                    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(-1, self.cfg.channels) / 32768.0
                    if self.cfg.channels == 2:
                        samples = samples.mean(axis=1, keepdims=True)
                    yield samples, self.cfg.sample_rate
                    return
                if "text/event-stream" not in response.headers.get("content-type", "").lower():
                    raise RuntimeError("audio.cpp did not return an SSE stream; check the model mode and server version")
                lines = response.aiter_lines().__aiter__()
                data_lines: list[str] = []
                got_audio = False
                got_done = False
                got_end = False
                while True:
                    try:
                        line = await self._wait(lines.__anext__(), self.cfg.idle_timeout_s)
                    except StopAsyncIteration:
                        break
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))
                    elif not line and data_lines:
                        data = "\n".join(data_lines)
                        data_lines.clear()
                        if data == "[DONE]":
                            got_end = True
                            break
                        try:
                            event = json.loads(data)
                        except ValueError as exc:
                            raise RuntimeError("audio.cpp returned invalid SSE JSON") from exc
                        if not isinstance(event, dict):
                            raise RuntimeError("audio.cpp returned a non-object SSE event")
                        kind = event.get("type")
                        if kind == "error":
                            error = event.get("error")
                            message = error.get("message", "unknown error") if isinstance(error, dict) else str(error)
                            if _busy_error(message):
                                raise _ServerBusy(f"audio.cpp stream error: {message}")
                            raise RuntimeError(f"audio.cpp stream error: {message}")
                        if kind == "speech.audio.delta":
                            if got_done:
                                raise RuntimeError("audio.cpp sent audio after the completion event")
                            audio = self._decode_audio(event.get("audio"))
                            got_audio = True
                            yield audio, self.cfg.sample_rate
                        elif kind == "speech.audio.done":
                            got_done = True
                if not (got_audio and got_done and got_end):
                    raise RuntimeError("audio.cpp stream ended before audio and completion markers arrived")
            finally:
                if lines is not None:
                    await lines.aclose()
                await stream.__aexit__(None, None, None)

    def _stream_segment(self, text: str, voice_prompt: Path | None) -> Iterator[tuple[np.ndarray, int]]:
        if self._cancelled():
            return
        lock = _server_lock(self.cfg.base_url)
        deadline = time.monotonic() + self.cfg.busy_wait_s
        while not lock.acquire(timeout=0.1):
            if self._cancelled():
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("audio.cpp is still busy with another speech request; try again shortly")
        loop = None
        reported_busy = False
        try:
            loop = asyncio.new_event_loop()
            while not self._cancelled():
                events = self._audio_events(text, voice_prompt)
                emitted = False
                try:
                    while not self._cancelled():
                        try:
                            item = loop.run_until_complete(events.__anext__())
                        except StopAsyncIteration:
                            return
                        emitted = True
                        yield item
                except StopAsyncIteration:
                    return
                except _StreamCancelled:
                    return
                except _ServerBusy as exc:
                    # Replaying after any audio would duplicate already spoken text.
                    if emitted or time.monotonic() >= deadline:
                        raise RuntimeError(f"{exc}. Another speech request may still be finishing.") from exc
                    if not reported_busy:
                        print(f"[TTS] {self.cfg.model} waiting for the audio.cpp server to become available", flush=True)
                        reported_busy = True
                    delay = min(0.25, max(0.0, deadline - time.monotonic()))
                    if self._cancel_event is not None:
                        self._cancel_event.wait(delay)
                    else:
                        time.sleep(delay)
                finally:
                    loop.run_until_complete(events.aclose())
        finally:
            try:
                if loop is not None:
                    try:
                        loop.run_until_complete(loop.shutdown_asyncgens())
                    finally:
                        loop.close()
            finally:
                lock.release()

    def _stream_segment_with_fallback(self, text: str, voice_prompt):
        emitted = False
        try:
            for audio, rate in self._stream_segment(text, voice_prompt):
                emitted = True
                yield audio, rate
        except (RuntimeError, httpx.HTTPError, OSError) as exc:
            if (emitted or self._cancelled() or self.cfg.family != 'breeze_tts'
                    or not self._fallback_url or not _cuda_unavailable(exc)):
                raise
            # Nothing from this segment has reached the listener, so retrying
            # cannot duplicate spoken words. Keep the existing turn reference.
            print(f'[BREEZE] CUDA synthesis failed ({exc}); retrying this segment on CPU.', flush=True)
            self.cfg = replace(self.cfg, base_url=self._fallback_url)
            self._fallback_url = None
            self.load()
            yield from self._stream_segment(text, voice_prompt)

    def _stream_with_breeze_reference(self, text: str, voice_prompt):
        if (self._breeze_voice_store is not None and voice_prompt is None
                and not self.prepare_breeze_voice()):
            return
        # Streaming remains incremental: audio is yielded as it arrives while
        # the first completed phrase is collected for later voice conditioning.
        capture = (self.cfg.family == "breeze_tts" and self.cfg.task == "tts"
                   and self._breeze_reference is None and voice_prompt is None
                   and not self.cfg.voice)
        pieces: list[np.ndarray] = []
        frames = 0
        max_frames = self.cfg.sample_rate * 15
        for audio, rate in self._stream_segment_with_fallback(text, voice_prompt):
            if capture:
                frames += len(audio)
                if rate != self.cfg.sample_rate or frames > max_frames:
                    capture = False
                    pieces.clear()
                else:
                    pieces.append(audio.copy())
            yield audio, rate
        # A cancelled or incomplete segment must never become a voice prompt.
        if capture and not self._cancelled() and frames >= self.cfg.sample_rate and pieces:
            samples = np.concatenate(pieces, axis=0)[:, 0]
            pcm = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype('<i2').tobytes()
            output = io.BytesIO()
            with wave.open(output, 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(self.cfg.sample_rate)
                wav.writeframes(pcm)
            self._breeze_reference = (base64.b64encode(output.getvalue()).decode('ascii'), text)

    def stream_text(self, text_chunks: Iterable[StreamingTextChunk], voice_prompt=None, config=None):
        if config is not None and config != self.cfg:
            raise ValueError("Configure audio.cpp using AudioCppConfig, not per-segment overrides")
        buffer = ""
        for event in text_chunks:
            if self._cancelled():
                return
            buffer += event.text or ""
            if event.flush or event.is_final:
                text, buffer = buffer.strip(), ""
                if text:
                    yield from self._stream_with_breeze_reference(text, voice_prompt)
        if buffer.strip() and not self._cancelled():
            yield from self._stream_with_breeze_reference(buffer.strip(), voice_prompt)

    def synthesize(self, text: str, voice_prompt=None, config=None, save_to=None):
        text = (text or "").strip()
        if not text:
            raise ValueError("Cannot synthesize empty text")
        parts = [audio[:, 0] for audio, _ in self.stream_text(
            [StreamingTextChunk(text=text, flush=True, is_final=True)], voice_prompt, config)]
        if not parts:
            raise RuntimeError("audio.cpp returned no audio")
        samples = np.concatenate(parts).astype(np.float32, copy=False)
        if save_to is not None:
            path = Path(save_to)
            path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(self.cfg.sample_rate)
                output.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        return torch.from_numpy(samples).unsqueeze(0), self.cfg.sample_rate
