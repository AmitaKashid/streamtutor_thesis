r"""Install and register the remaining StreamTutor speech models.

Run with the existing audio.cpp server serving Kokoro:
    .venv\Scripts\python.exe scripts\setup_audio_cpp_all_models.py

Qwen3, Chatterbox and Voxtral need about 8.52 GB of downloads in total.
Each completed package is independently registered. Interrupted downloads can
be resumed. The running server must be restarted after registration.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tts.audio_cpp_catalog import get_model
from scripts.register_audio_cpp_model import register


@dataclass(frozen=True)
class Package:
    model_id: str
    name: str
    size: int
    sha256: str
    url: str


PACKAGES = {
    "qwen3": Package(
        "qwen3", "streamtutor-qwen3-0.6b-customvoice-q8-e2ac7876.gguf", 1710423328,
        "e2ac7876efd8eb6407dd9e152999782167eea3b9e0362deb6f4c965c43f108f5",
        "https://huggingface.co/delebash/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF/resolve/5c14bf487cbb232c08ca8644e569984d9f653a39/qwen3-tts-12hz-0.6b-customvoice-q8_0.gguf",
    ),
    "chatterbox": Package(
        "chatterbox", "streamtutor-chatterbox-q8-45d71d8d.gguf", 2088399204,
        "45d71d8d248ba831014813bbbbba74c7d786dd9447c02090fe05c44344f69453",
        "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/6f45df32f8fb283e4cfce3d3e1cb7688986fcbe6/Chatterbox-GGUF/chatterbox-q8_0.gguf",
    ),
    "voxtral": Package(
        "voxtral", "streamtutor-voxtral-4b-q8-46eca2bf.gguf", 4722918208,
        "46eca2bfc66c89c415b66995d3544e91dea3320c93765ec0596f5c616354972d",
        "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/f861648c0c1f4da9f18e9a0ce5e217b0679bb2f5/Voxtral-4B-TTS-2603-GGUF/voxtral-4b-tts-2603-q8_0.gguf",
    ),
}
REFERENCE_TEXT = (
    "Hello and welcome to StreamTutor. Today we will learn how decision trees "
    "split data into smaller groups to make predictions. Let's work through "
    "an example together, one step at a time."
)
MAX_REFERENCE_BYTES = 5 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_file(path: Path, package: Package) -> bool:
    if not path.is_file():
        return False
    print(f"[VERIFY] {path.name}", flush=True)
    return path.stat().st_size == package.size and sha256_file(path) == package.sha256


def download(package: Package, destination: Path, *, opener=None) -> Path:
    """Resume a pinned file without overwriting an unrelated existing file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if checked_file(destination, package):
            print(f"[REUSE] {package.model_id}: verified existing weights", flush=True)
            return destination
        raise RuntimeError(f"Existing model has a different size or SHA-256: {destination}. It was not changed.")
    part = destination.with_name(destination.name + ".streamtutor-part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > package.size:
        raise RuntimeError(f"Partial download is larger than expected: {part}. Move it aside and retry.")
    if offset == package.size:
        if not checked_file(part, package):
            raise RuntimeError(f"Partial download checksum is invalid: {part}. Move it aside and retry.")
    else:
        need = package.size - offset
        free = shutil.disk_usage(destination.parent).free
        if free < need + 256 * 1024 * 1024:
            raise RuntimeError(f"Not enough free disk space for {package.model_id}: need about {(need + 256 * 1024 * 1024) / 1e9:.2f} GB, have {free / 1e9:.2f} GB.")
        headers = {"User-Agent": "StreamTutor-audio-cpp-setup/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(package.url, headers=headers)
        print(f"[DOWNLOAD] {package.model_id}: {package.size / 1e9:.2f} GB; resuming at {offset / 1e9:.2f} GB", flush=True)
        open_url = opener or urllib.request.build_opener()
        try:
            with open_url.open(request, timeout=60) as response:
                status = response.getcode()
                if offset:
                    match = re.match(r"^bytes (\d+)-(\d+)/(\d+|\*)$", response.headers.get("Content-Range", ""))
                    if status != 206 or not match or int(match.group(1)) != offset:
                        raise RuntimeError("The download server did not honor the resume request; the existing partial file was preserved.")
                elif status != 200:
                    raise RuntimeError(f"Unexpected download status {status}")
                position, next_report = offset, offset + 64 * 1024 * 1024
                # An interrupted first request can leave an empty partial file.
                with part.open("r+b" if part.exists() else "xb") as output:
                    output.seek(0, os.SEEK_END)
                    if output.tell() != offset:
                        raise RuntimeError(f"Partial download changed concurrently: {part}. Retry setup.")
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        position += len(block)
                        if position > package.size:
                            raise RuntimeError("Download exceeded the expected model size; partial file was preserved.")
                        output.write(block)
                        if position >= next_report:
                            print(f"  {package.model_id}: {position / package.size * 100:.0f}%", flush=True)
                            next_report = position + 64 * 1024 * 1024
        except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
            raise RuntimeError(f"Download of {package.model_id} interrupted: {exc}. Re-run to resume.") from exc
        if not checked_file(part, package):
            actual = part.stat().st_size
            if actual < package.size:
                raise RuntimeError(f"Incomplete download for {package.model_id}: {actual} of {package.size} bytes. Re-run to resume.")
            raise RuntimeError(f"Checksum mismatch: {part}. Move the partial file aside and retry.")
    # A same-volume hard link publishes the verified file without ever replacing
    # an existing destination, including when another installer races this one.
    try:
        os.link(part, destination)
    except OSError as exc:
        raise RuntimeError(f"Cannot publish {destination} without replacing an existing file: {exc}. The verified partial was preserved.") from exc
    part.unlink()
    print(f"[OK] {package.model_id}: model file verified", flush=True)
    return destination


def read_configuration(path: Path) -> dict:
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read {path}: {exc}. Run the original audio.cpp setup first.") from exc
    if not isinstance(config, dict) or not isinstance(config.get("models"), list):
        raise RuntimeError(f"{path} must contain a models list.")
    return config


def existing_registration(config_path: Path, model_id: str) -> bool:
    """Keep compatible existing registrations, including custom server options."""
    profile = get_model(model_id)
    matches = [item for item in read_configuration(config_path)["models"]
               if isinstance(item, dict) and item.get("id") == profile.server_model]
    if len(matches) > 1:
        raise RuntimeError(f"Duplicate server model ID {profile.server_model!r}; inspect {config_path}.")
    if not matches:
        return False
    model = matches[0]
    if any(model.get(field) != getattr(profile, field) for field in ("family", "task", "mode")):
        raise RuntimeError(f"Existing {profile.server_model!r} has a different family, task or mode. Its settings were not overwritten.")
    path_value = model.get("path")
    if not isinstance(path_value, str) or not path_value.strip():
        raise RuntimeError(f"Existing {profile.server_model!r} has no model path.")
    model_path = Path(path_value).expanduser()
    if not model_path.is_absolute():
        model_path = config_path.parent / model_path
    if not model_path.is_file():
        raise RuntimeError(f"Existing {profile.server_model!r} points to a missing model: {model_path}. No settings were changed.")
    if model_id == "chatterbox" and not model.get("default_voice_preset"):
        raise RuntimeError("Existing Chatterbox entry has no default reference voice; set one in server.json and restart audio.cpp.")
    print(f"[REUSE] {model_id}: compatible server entry already exists; inference has not been tested", flush=True)
    return True


def validate_reference(raw: bytes) -> None:
    if not raw or len(raw) > MAX_REFERENCE_BYTES:
        raise RuntimeError("Reference WAV is empty or larger than 5 MiB.")
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            frames, channels, width = wav.getnframes(), wav.getnchannels(), wav.getsampwidth()
            if frames <= 0 or wav.getframerate() <= 0:
                raise RuntimeError("Reference WAV has no audio.")
            if len(wav.readframes(frames)) != frames * channels * width:
                raise RuntimeError("Reference WAV has incomplete audio frames.")
    except (wave.Error, EOFError) as exc:
        raise RuntimeError(f"Reference is not a supported PCM WAV: {exc}") from exc


def create_reference(server_url: str, destination: Path) -> Path:
    """Use the already-running Kokoro model for a local synthetic reference."""
    if destination.exists():
        validate_reference(destination.read_bytes())
        print(f"[REUSE] Existing Chatterbox reference: {destination}", flush=True)
        return destination
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{server_url.rstrip('/')}/v1/models", timeout=10) as response:
            entries = json.load(response).get("data", [])
        entry = next((item for item in entries if isinstance(item, dict) and item.get("id") == "streamtutor-tts"), None)
        if not entry or entry.get("family") != "kokoro_tts" or entry.get("task") != "tts":
            raise RuntimeError("The running server does not expose streamtutor-tts as the Kokoro TTS model.")
        body = json.dumps({"model": "streamtutor-tts", "input": REFERENCE_TEXT,
                           "voice": "af_heart", "response_format": "wav"}).encode("utf-8")
        request = urllib.request.Request(f"{server_url.rstrip('/')}/v1/audio/speech", data=body,
                                         headers={"Content-Type": "application/json", "Accept": "audio/wav"})
        print("[VOICE] Generating a local Kokoro reference for Chatterbox...", flush=True)
        with opener.open(request, timeout=180) as response:
            raw = response.read(MAX_REFERENCE_BYTES + 1)
    except (OSError, urllib.error.URLError, ValueError) as exc:
        raise RuntimeError(f"Could not generate the reference from {server_url}: {exc}. Start audio.cpp with Kokoro and rerun.") from exc
    validate_reference(raw)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("xb") as output:
            output.write(raw)
    except FileExistsError:
        validate_reference(destination.read_bytes())
    print(f"[OK] Chatterbox reference: {destination}", flush=True)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(PACKAGES), default=list(PACKAGES))
    parser.add_argument("--install-dir", type=Path, default=Path.home() / "audio-cpp-streamtutor")
    parser.add_argument("--server-url", default=os.getenv("AUDIOCPP_BASE_URL", "http://127.0.0.1:8097"))
    parser.add_argument("--voice-ref", type=Path, help="Optional existing PCM WAV for Chatterbox")
    args = parser.parse_args()
    config_path = args.install_dir / "server.json"
    try:
        read_configuration(config_path)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print("Audio.cpp model setup: Qwen3, Chatterbox and Voxtral.", flush=True)
    print("The first complete setup downloads up to 8.52 GB. Existing model entries are preserved.", flush=True)
    print("Voxtral weights and presets are CC BY-NC 4.0. Qwen uses a pinned third-party 0.6B GGUF conversion.", flush=True)
    failures = []
    for model_id in dict.fromkeys(args.models):
        try:
            if existing_registration(config_path, model_id):
                continue
            package = PACKAGES[model_id]
            weights = download(package, args.install_dir / "models" / package.name)
            voice = None
            if model_id == "chatterbox":
                voice = args.voice_ref or create_reference(
                    args.server_url, args.install_dir / "voices" / "streamtutor-kokoro-reference.wav")
            print("[REGISTER] " + register(config_path, model_id, weights, voice), flush=True)
        except (OSError, RuntimeError, ValueError) as exc:
            failures.append((model_id, str(exc)))
            print(f"[ERROR] {model_id}: {exc}", file=sys.stderr, flush=True)
    print("\nRestart the audio.cpp server to load changes. Existing SSH tunnels and cluster jobs are not touched.", flush=True)
    if failures:
        print("Some models still need attention:", file=sys.stderr)
        for model_id, message in failures:
            print(f"  {model_id}: {message}", file=sys.stderr)
        return 1
    print("All requested model entries are configured. Run the per-model probes to verify actual synthesis.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
