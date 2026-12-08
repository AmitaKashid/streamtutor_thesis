"""Describe which catalog choices are registered on the audio.cpp server."""
from __future__ import annotations

import httpx

from tts.audio_cpp_catalog import SpeechModel
from tts.audio_cpp_routes import audio_cpp_base_url


def speech_model_choices(models: dict[str, SpeechModel]) -> list[dict[str, str]]:
    """Report registration and compatibility, not successful model inference."""
    # Query each distinct endpoint once. One unavailable server must not hide
    # models hosted by another server.
    servers: dict[str, tuple[dict[str, dict], str]] = {}
    with httpx.Client(timeout=3.0, trust_env=False) as client:
        for base_url in dict.fromkeys(audio_cpp_base_url(model.id) for model in models.values()):
            try:
                response = client.get(f"{base_url}/v1/models")
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                    raise ValueError("unexpected model list")
                registered = {entry["id"]: entry for entry in payload["data"]
                              if isinstance(entry, dict) and isinstance(entry.get("id"), str)}
                servers[base_url] = registered, ""
            except (httpx.HTTPError, ValueError):
                servers[base_url] = {}, "audio.cpp is not reachable; start it and refresh this page."

    result = []
    for model in models.values():
        registered, error = servers[audio_cpp_base_url(model.id)]
        reason = model.disabled_reason or error
        entry = registered.get(model.server_model)
        if not reason and entry is None:
            reason = "Model is not registered. Run scripts/setup_audio_cpp_all_models.py, restart audio.cpp, then refresh."
        elif not reason and any(entry.get(key) != getattr(model, key) for key in ("family", "task", "mode")):
            reason = "Registered model family, task or mode does not match the catalog; check the audio.cpp configuration."
        result.append({"id": model.id, "label": model.label, "disabled_reason": reason})
    return result
