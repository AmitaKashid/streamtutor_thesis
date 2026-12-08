"""Validated speech-model catalog shared by the API, CLI and setup tools."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_CATALOG = Path(__file__).with_name("audio_cpp_models.json")


@dataclass(frozen=True)
class SpeechModel:
    id: str
    label: str
    server_model: str
    family: str
    task: str
    mode: str
    sample_rate: int
    channels: int
    voice: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    disabled_reason: str = ""


def load_catalog(path: Path | None = None) -> dict[str, SpeechModel]:
    source = path or Path(os.environ.get("AUDIOCPP_MODEL_CATALOG", str(DEFAULT_CATALOG)))
    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read speech model catalog {source}: {exc}") from exc
    rows = data.get("models") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{source}: models must be a non-empty list")
    catalog: dict[str, SpeechModel] = {}
    allowed = set(SpeechModel.__dataclass_fields__)
    for row in rows:
        if not isinstance(row, dict) or set(row) - allowed:
            raise ValueError(f"{source}: invalid model entry or unknown fields: {row!r}")
        try:
            model = SpeechModel(**row)
        except TypeError as exc:
            raise ValueError(f"{source}: incomplete model entry: {exc}") from exc
        if not isinstance(model.id, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", model.id):
            raise ValueError(f"{source}: invalid model id {model.id!r}")
        if model.id == "audio_cpp" or model.id in catalog:
            raise ValueError(f"{source}: reserved or duplicate model id {model.id!r}")
        for value in (model.label, model.server_model, model.family):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{source}: label, server_model and family must be non-empty strings")
        if (not isinstance(model.task, str) or model.task not in {"tts", "clon", "vdes"}
                or not isinstance(model.mode, str) or model.mode not in {"streaming", "offline"}):
            raise ValueError(f"{source}: unsupported speech task or mode for {model.id}")
        if type(model.sample_rate) is not int or not 1000 <= model.sample_rate <= 384000:
            raise ValueError(f"{source}: invalid sample rate for {model.id}")
        if type(model.channels) is not int or model.channels not in (1, 2):
            raise ValueError(f"{source}: channels must be 1 or 2 for {model.id}")
        if not isinstance(model.voice, str) or not isinstance(model.options, dict) or not isinstance(model.disabled_reason, str):
            raise ValueError(f"{source}: invalid voice, options or disabled_reason for {model.id}")
        catalog[model.id] = model
    if "kokoro" not in catalog:
        raise ValueError(f"{source}: the default 'kokoro' entry is required")
    return catalog


@lru_cache(maxsize=1)
def speech_models() -> dict[str, SpeechModel]:
    """Catalog changes take effect after the API process is restarted."""
    return load_catalog()


def get_model(model_id: str) -> SpeechModel:
    try:
        model = speech_models()[model_id]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unknown TTS model {model_id!r}; check the speech model catalog.") from exc
    if model.disabled_reason:
        raise ValueError(f"{model.label} is unavailable: {model.disabled_reason}")
    return model
