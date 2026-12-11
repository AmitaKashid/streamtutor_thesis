"""Persist a synthetic, non-conversation voice reference for BreezeTTS.

Only a fixed bootstrap sentence is stored. Student questions and answers must
never be used as a shared reference. Publication uses a no-overwrite hard link
so competing application processes cannot silently replace an existing voice.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import tempfile
import threading
import wave
from pathlib import Path
from typing import Callable


REFERENCE_TEXT = "A decision tree asks a question about the data."
REFERENCE_NAME = "streamtutor-breeze2-reference-v1.json"
MAX_BYTES = 2 * 1024 * 1024


def _validate_wav(data: bytes) -> None:
    if not isinstance(data, bytes) or len(data) > MAX_BYTES:
        raise ValueError("reference is missing or too large")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (24000, 1, 2, "NONE"):
                raise ValueError("reference must be 24 kHz mono PCM16")
            frames = wav.getnframes()
            if not 24000 <= frames <= 15 * 24000:
                raise ValueError("reference must be between 1 and 15 seconds")
            pcm = wav.readframes(frames)
            if len(pcm) != frames * 2 or not any(pcm):
                raise ValueError("reference is incomplete or silent")
    except (wave.Error, EOFError) as exc:
        raise ValueError("reference is not a valid WAV") from exc


class BreezeVoiceStore:
    """Share one immutable voice between requests without holding a server lock."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else Path.home() / "audio-cpp-streamtutor" / "voices" / REFERENCE_NAME
        self._condition = threading.Condition()
        self._building = False
        self._reference: tuple[str, str] | None = None

    def _read(self) -> tuple[str, str]:
        try:
            if self.path.stat().st_size > MAX_BYTES * 2:
                raise ValueError("reference file is too large")
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or doc.get("version") != 1 or doc.get("text") != REFERENCE_TEXT:
                raise ValueError("reference metadata is invalid")
            encoded = doc["audio_base64"]
            data = base64.b64decode(encoded, validate=True)
            if hashlib.sha256(data).hexdigest() != doc.get("sha256"):
                raise ValueError("reference checksum does not match")
            _validate_wav(data)
            return encoded, REFERENCE_TEXT
        except (ValueError, KeyError, TypeError, binascii.Error, OSError) as exc:
            raise RuntimeError(f"Cannot use saved Breeze voice at {self.path}: {exc}. Move the file aside to create a new voice.") from exc

    def _publish(self, data: bytes) -> tuple[str, str]:
        _validate_wav(data)
        encoded = base64.b64encode(data).decode("ascii")
        doc = {"version": 1, "text": REFERENCE_TEXT, "sha256": hashlib.sha256(data).hexdigest(), "audio_base64": encoded}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".breeze-reference-", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(doc, out, ensure_ascii=True, separators=(",", ":"))
                out.flush()
                os.fsync(out.fileno())
            try:
                os.link(temporary, self.path)
            except FileExistsError:
                # Another process won the race. All callers adopt its voice.
                return self._read()
            return encoded, REFERENCE_TEXT
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def get_or_create(self, build: Callable[[], bytes | None], cancelled: Callable[[], bool]) -> tuple[str, str] | None:
        with self._condition:
            while self._building and not cancelled():
                self._condition.wait(timeout=0.1)
            if cancelled():
                return None
            if self._reference is not None:
                return self._reference
            self._building = True

        reference = None
        try:
            if self.path.exists():
                reference = self._read()
            else:
                data = build()
                if data is not None and not cancelled():
                    reference = self._publish(data)
            return reference
        finally:
            with self._condition:
                if reference is not None:
                    self._reference = reference
                self._building = False
                self._condition.notify_all()
