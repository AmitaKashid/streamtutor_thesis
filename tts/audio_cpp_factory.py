"""Translate a visible model selection into the common audio.cpp adapter."""
from __future__ import annotations

import os

from tts.audio_cpp_catalog import get_model
from tts.audio_cpp_engine import AudioCppConfig, AudioCppEngine
from tts.audio_cpp_routes import audio_cpp_base_url


def build_audio_cpp_engine(model_id: str) -> AudioCppEngine:
    model = get_model(model_id)
    try:
        config = AudioCppConfig(
            base_url=audio_cpp_base_url(model_id),
            connect_timeout_s=float(os.getenv("AUDIOCPP_CONNECT_TIMEOUT_S", "5")),
            idle_timeout_s=float(os.getenv("AUDIOCPP_IDLE_TIMEOUT_S", "180")),
            busy_wait_s=float(os.getenv("AUDIOCPP_BUSY_WAIT_S", "30")),
            playback_buffer=os.getenv("AUDIOCPP_PLAYBACK_BUFFER", "auto").strip().lower(),
            model=model.server_model, family=model.family, task=model.task,
            mode=model.mode, sample_rate=model.sample_rate, channels=model.channels,
            voice=model.voice, options=dict(model.options),
            speed=float(os.getenv("AUDIOCPP_KOKORO_SPEED", "1")) if model_id == "kokoro" else 1.0,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid audio.cpp settings for {model_id!r}: {exc}") from exc
    return AudioCppEngine(config)
