"""Exercise provisioning with small fixtures and a local HTTP server."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from scripts import setup_audio_cpp_all_models as setup
from tts.audio_cpp_catalog import load_catalog
from tts.audio_cpp_discovery import speech_model_choices


WEIGHTS = b"fixture model contents"


def wav_bytes():
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\x00\x00" * 240)
    return out.getvalue()


class FixtureHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    ignore_range = False
    request_count = 0
    models = [{"id": "streamtutor-tts", "family": "kokoro_tts", "task": "tts", "mode": "streaming"}]

    def reply(self, status, body, content_type="application/octet-stream", extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        type(self).request_count += 1
        if self.path == "/v1/models":
            self.reply(200, json.dumps({"data": type(self).models}).encode(), "application/json")
        elif self.path.startswith("/weights"):
            range_header = self.headers.get("Range")
            if range_header and not type(self).ignore_range:
                offset = int(range_header.removeprefix("bytes=").removesuffix("-"))
                self.reply(206, WEIGHTS[offset:], extra={"Content-Range": f"bytes {offset}-{len(WEIGHTS)-1}/{len(WEIGHTS)}"})
            else:
                self.reply(200, WEIGHTS)
        else:
            self.reply(404, b"")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        data = json.loads(self.rfile.read(length))
        if self.path == "/v1/audio/speech" and data.get("model") == "streamtutor-tts":
            self.reply(200, wav_bytes(), "audio/wav")
        else:
            self.reply(400, b"bad request")

    def log_message(self, *_):
        pass


@contextlib.contextmanager
def fixture_server():
    FixtureHandler.ignore_range = False
    FixtureHandler.request_count = 0
    FixtureHandler.models = [{"id": "streamtutor-tts", "family": "kokoro_tts", "task": "tts", "mode": "streaming"}]
    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def package(model_id, url, sha=None):
    return setup.Package(model_id, f"{model_id}.gguf", len(WEIGHTS),
                         sha or hashlib.sha256(WEIGHTS).hexdigest(), url + "/weights")


class DownloadTest(unittest.TestCase):
    def test_resume_and_existing_empty_partial_are_verified(self):
        with tempfile.TemporaryDirectory() as root, fixture_server() as url:
            dest = Path(root) / "model.gguf"
            part = dest.with_name(dest.name + ".streamtutor-part")
            part.write_bytes(WEIGHTS[:8])
            setup.download(package("qwen3", url), dest)
            self.assertEqual(dest.read_bytes(), WEIGHTS)
            self.assertFalse(part.exists())
            dest.unlink()
            part.touch()
            setup.download(package("qwen3", url), dest)
            self.assertEqual(dest.read_bytes(), WEIGHTS)

    def test_refused_resume_and_checksum_failure_preserve_files(self):
        with tempfile.TemporaryDirectory() as root, fixture_server() as url:
            dest = Path(root) / "model.gguf"
            part = dest.with_name(dest.name + ".streamtutor-part")
            part.write_bytes(WEIGHTS[:8])
            FixtureHandler.ignore_range = True
            with self.assertRaisesRegex(RuntimeError, "did not honor"):
                setup.download(package("qwen3", url), dest)
            self.assertEqual(part.read_bytes(), WEIGHTS[:8])
            part.unlink()
            with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
                setup.download(package("qwen3", url, "0" * 64), dest)
            self.assertEqual(part.read_bytes(), WEIGHTS)
            self.assertFalse(dest.exists())

    def test_existing_unrelated_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as root, fixture_server() as url:
            dest = Path(root) / "model.gguf"
            dest.write_bytes(b"my existing file")
            with self.assertRaisesRegex(RuntimeError, "different size or SHA-256"):
                setup.download(package("qwen3", url), dest)
            self.assertEqual(dest.read_bytes(), b"my existing file")
            self.assertEqual(FixtureHandler.request_count, 0)

    def test_insufficient_space_makes_no_request(self):
        with tempfile.TemporaryDirectory() as root, fixture_server() as url:
            dest = Path(root) / "model.gguf"
            with patch.object(setup.shutil, "disk_usage", return_value=type("Usage", (), {"free": 0})()):
                with self.assertRaisesRegex(RuntimeError, "Not enough free disk"):
                    setup.download(package("qwen3", url), dest)
            self.assertEqual(FixtureHandler.request_count, 0)


class SetupTest(unittest.TestCase):
    def test_all_models_register_and_rerun_reuses_them(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_server() as url:
            root = Path(tmp)
            existing = {"id": "streamtutor-tts", "path": "kokoro.gguf", "family": "kokoro_tts", "task": "tts", "mode": "streaming"}
            config = {"host": "127.0.0.1", "lazy_load": True, "custom": {"keep": 1}, "models": [existing]}
            (root / "server.json").write_text(json.dumps(config), encoding="utf-8")
            packages = {key: package(key, url) for key in ("qwen3", "chatterbox", "voxtral")}
            arguments = ["setup_audio_cpp_all_models.py", "--install-dir", str(root), "--server-url", url]
            with patch.object(setup, "PACKAGES", packages), patch.object(sys, "argv", arguments):
                self.assertEqual(setup.main(), 0)
                after = json.loads((root / "server.json").read_text(encoding="utf-8"))
                self.assertEqual(after["models"][0], existing)
                self.assertEqual(after["custom"], {"keep": 1})
                entries = {item["id"]: item for item in after["models"]}
                self.assertEqual(set(entries), {"streamtutor-tts", "streamtutor-qwen3", "streamtutor-chatterbox", "streamtutor-voxtral"})
                self.assertEqual(entries["streamtutor-chatterbox"]["mode"], "offline")
                voice = Path(entries["streamtutor-chatterbox"]["default_voice_preset"]["voice_ref"])
                self.assertEqual(voice.read_bytes(), wav_bytes())
                self.assertEqual(len(list(root.glob("server.json.backup-*"))), 3)
                self.assertEqual(setup.main(), 0)
                self.assertEqual(json.loads((root / "server.json").read_text(encoding="utf-8")), after)
                self.assertEqual(len(list(root.glob("server.json.backup-*"))), 3)

    def test_failure_does_not_prevent_other_models_registration(self):
        with tempfile.TemporaryDirectory() as tmp, fixture_server() as url:
            root = Path(tmp)
            (root / "server.json").write_text('{"models": []}', encoding="utf-8")
            packages = {key: package(key, url) for key in ("qwen3", "chatterbox", "voxtral")}
            packages["chatterbox"] = package("chatterbox", url, "0" * 64)
            arguments = ["setup_audio_cpp_all_models.py", "--install-dir", str(root), "--server-url", url]
            with patch.object(setup, "PACKAGES", packages), patch.object(sys, "argv", arguments):
                self.assertEqual(setup.main(), 1)
            ids = [row["id"] for row in json.loads((root / "server.json").read_text())["models"]]
            self.assertEqual(ids, ["streamtutor-qwen3", "streamtutor-voxtral"])

    def test_truncated_reference_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete audio frames"):
            setup.validate_reference(wav_bytes()[:-2])


class DiscoveryTest(unittest.TestCase):
    def test_only_compatible_registrations_are_selectable(self):
        with fixture_server() as url, patch.dict("os.environ", {"AUDIOCPP_BASE_URL": url}):
            choices = {row["id"]: row for row in speech_model_choices(load_catalog())}
            self.assertEqual(choices["kokoro"]["disabled_reason"], "")
            self.assertIn("not registered", choices["qwen3"]["disabled_reason"])
            self.assertIn("not registered", choices["chatterbox_stream"]["disabled_reason"])
            FixtureHandler.models.append({"id": "streamtutor-chatterbox", "family": "chatterbox", "task": "tts", "mode": "offline", "loaded": False})
            FixtureHandler.models.append({"id": "streamtutor-qwen3", "family": "qwen3_tts", "task": "tts", "mode": "offline"})
            choices = {row["id"]: row for row in speech_model_choices(load_catalog())}
            self.assertEqual(choices["chatterbox"]["disabled_reason"], "")
            self.assertEqual(choices["chatterbox_stream"]["disabled_reason"], "")
            self.assertIn("does not match", choices["qwen3"]["disabled_reason"])

    def test_offline_server_reports_models_unavailable(self):
        with fixture_server() as url:
            pass
        with patch.dict("os.environ", {"AUDIOCPP_BASE_URL": url}):
            choices = speech_model_choices(load_catalog())
        self.assertTrue(all("not reachable" in row["disabled_reason"] for row in choices))


if __name__ == "__main__":
    unittest.main()
