r"""Register a downloaded catalog model in the local audio.cpp server config.

Run with the audio.cpp server stopped; restart it afterward. The existing
configuration is backed up and no existing model entry is replaced.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts.audio_cpp_catalog import get_model, speech_models


def register(config_path: Path, model_id: str, model_path: Path,
             voice_ref: Path | None = None, reference_text: str | None = None) -> str:
    model = get_model(model_id)
    model_path = model_path.expanduser().resolve()
    if not model_path.exists():
        raise ValueError(f"Model package does not exist: {model_path}")
    if model.family == "chatterbox" and voice_ref is None:
        raise ValueError("Chatterbox requires --voice-ref with a reference WAV.")
    if reference_text and voice_ref is None:
        raise ValueError("--reference-text requires --voice-ref.")
    entry = {"id": model.server_model, "family": model.family, "path": str(model_path),
             "task": model.task, "mode": model.mode}
    if voice_ref is not None:
        voice_ref = voice_ref.expanduser().resolve()
        if not voice_ref.is_file() or voice_ref.suffix.lower() != ".wav":
            raise ValueError(f"Reference WAV not found: {voice_ref}")
        try:
            with wave.open(str(voice_ref), "rb") as reference:
                if reference.getnframes() <= 0 or reference.getframerate() <= 0:
                    raise ValueError("reference contains no audio")
        except (OSError, EOFError, wave.Error, ValueError) as exc:
            raise ValueError(f"Invalid reference WAV {voice_ref}: {exc}") from exc
        if model.voice:
            raise ValueError("Remove the catalog's native voice before configuring a reference WAV.")
        entry["default_voice_preset"] = {"voice_ref": str(voice_ref)}
        if reference_text:
            entry["default_voice_preset"]["reference_text"] = reference_text
    try:
        original = config_path.read_bytes()
        config = json.loads(original.decode("utf-8-sig"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Cannot read audio.cpp server configuration {config_path}: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(config.get("models"), list):
        raise ValueError("The audio.cpp configuration must contain a models list.")
    for existing in config["models"]:
        if isinstance(existing, dict) and existing.get("id") == model.server_model:
            if existing == entry:
                return "The identical model entry is already registered; no changes made."
            raise ValueError(f"Server model id {model.server_model!r} already exists with different settings; no changes made.")
    # Keep every original entry, settings and a unique backup. Never rewrite a
    # running server in memory; this takes effect on its next startup.
    number = 1
    while True:
        backup = config_path.with_name(f"{config_path.name}.backup-{number}")
        try:
            with backup.open("xb") as output:
                output.write(original)
            break
        except FileExistsError:
            number += 1
    config["models"].append(entry)
    fd, temp_name = tempfile.mkstemp(prefix=".audio-cpp-config-", suffix=".json", dir=config_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as output:
            json.dump(config, output, indent=2, ensure_ascii=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        shutil.copymode(config_path, temp_name)
        if config_path.read_bytes() != original:
            raise ValueError("The server config changed during registration; no replacement was made. Retry after inspecting it.")
        os.replace(temp_name, config_path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return f"Registered {model_id} as {model.server_model}; backup: {backup}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=list(speech_models()))
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--server-config", type=Path,
                        default=Path.home() / "audio-cpp-streamtutor" / "server.json")
    parser.add_argument("--voice-ref", type=Path)
    parser.add_argument("--reference-text")
    args = parser.parse_args()
    try:
        print(register(args.server_config, args.model, args.model_path, args.voice_ref, args.reference_text))
        print("Restart audio.cpp, then probe this model before using it in the tutor.")
    except ValueError as exc:
        parser.exit(1, f"Registration failed: {exc}\n")


if __name__ == "__main__":
    main()
