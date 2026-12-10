"""Start the normal StreamTutor stack with locally tested CUDA TTS routes.

Run from the StreamTutor project root using its .venv Python. This prepares
and starts (or safely reuses) the local CUDA speech server, then runs the
existing scripts/start_all_models.py. The regular launcher's own cleanup and
Slurm-job submission still apply. The selected GPU routes reflect local probes.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HOST = "127.0.0.1"
CUDA_PORT = 8098
CUDA_URL = f"http://{HOST}:{CUDA_PORT}"
CPU_URL = f"http://{HOST}:8097"
QWEN_ID = "streamtutor-qwen3"
MODEL_SPECS = {
    "streamtutor-tts": ("kokoro_tts", "tts", "streaming"),
    "streamtutor-qwen3": ("qwen3_tts", "tts", "streaming"),
    "streamtutor-chatterbox": ("chatterbox", "tts", "offline"),
    "streamtutor-voxtral": ("voxtral_tts", "tts", "streaming"),
}
MULTI_IDS = set(MODEL_SPECS)
BREEZE_ID = "streamtutor-breeze2"
BREEZE_SPEC = ("breeze_tts", "tts", "streaming")
ROUTED_MODELS = ("kokoro", "chatterbox", "chatterbox_stream", "voxtral", "qwen3")


def local_json(url: str) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=2) as response:
        data = json.load(response)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid JSON response from {url}")
    return data


def inspect_cuda_server() -> set[str]:
    health = local_json(f"{CUDA_URL}/health")
    if health.get("status") != "ok" or health.get("backend") != "cuda":
        raise RuntimeError("The service on port 8098 is not a healthy CUDA audio.cpp server.")
    data = local_json(f"{CUDA_URL}/v1/models").get("data")
    if not isinstance(data, list):
        raise RuntimeError("The CUDA server did not return a valid model list.")
    models = {item.get("id"): item for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)}
    if set(models) not in ({QWEN_ID}, MULTI_IDS, MULTI_IDS | {BREEZE_ID}):
        raise RuntimeError("The server on port 8098 does not contain the expected StreamTutor TTS models.")
    for model_id, item in models.items():
        expected = BREEZE_SPEC if model_id == BREEZE_ID else MODEL_SPECS[model_id]
        if (item.get("family"), item.get("task"), item.get("mode")) != expected:
            raise RuntimeError(f"The CUDA server's {model_id} family, task or mode is incompatible.")
    return set(models)


def port_listening() -> bool:
    try:
        with socket.create_connection((HOST, CUDA_PORT), timeout=1):
            return True
    except OSError:
        return False


def ensure_cuda_server(project: Path, config_path: Path | None = None) -> set[str]:
    if port_listening():
        try:
            models = inspect_cuda_server()
        except (OSError, ValueError, RuntimeError, urllib.error.URLError) as exc:
            raise RuntimeError(f"Port 8098 is already in use, but its service cannot be safely reused: {exc}. Nothing was stopped.") from exc
        print("[CUDA] Reusing the existing compatible server on port 8098.", flush=True)
        return models

    script = project / "scripts" / "start_audio_cpp_cuda_multi.ps1"
    command = ["powershell.exe", "-NoExit", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    if config_path is not None:
        command.extend(["-ConfigPath", str(config_path)])
    subprocess.Popen(command, cwd=project, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
    print("[CUDA] Starting audio.cpp in a separate window; waiting for its health check...", flush=True)
    deadline = time.monotonic() + 45
    last_error = None
    while time.monotonic() < deadline:
        try:
            models = inspect_cuda_server()
            print("[CUDA] The speech server is ready on port 8098.", flush=True)
            return models
        except (OSError, ValueError, RuntimeError, urllib.error.URLError) as exc:
            last_error = exc
            time.sleep(0.5)
    raise RuntimeError(f"The CUDA server did not become ready. Check its window for the error. Last check: {last_error}")


def startup_environment(environ: dict[str, str], models: set[str]) -> dict[str, str]:
    env = environ.copy()
    for model in ROUTED_MODELS:
        env.pop(f"AUDIOCPP_{model.upper()}_BASE_URL", None)
    env.update({
        "AUDIOCPP_BASE_URL": CPU_URL,
        "AUDIOCPP_QWEN3_BASE_URL": CUDA_URL,
        "AUDIOCPP_CAPTIONS": "acoustic",
        "AUDIOCPP_PLAYBACK_BUFFER": "auto",
        "AUDIOCPP_IDLE_TIMEOUT_S": "900",
    })
    if MULTI_IDS.issubset(models):
        # These routes passed the local warm-synthesis probe. GPU headroom may
        # change at runtime. Voxtral did not pass the available-memory guard.
        for model in ("kokoro", "chatterbox", "chatterbox_stream"):
            env[f"AUDIOCPP_{model.upper()}_BASE_URL"] = CUDA_URL
    return env


def run(project: Path) -> int:
    required = (project / "scripts" / "prepare_audio_cpp_cuda_multi.py",
                project / "scripts" / "start_audio_cpp_cuda_multi.ps1",
                project / "scripts" / "start_all_models.py")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Required scripts are missing. Run from the llmtutor folder and check that the latest patch was applied: " + ", ".join(missing))
    print("[SETUP] Preparing the existing models for the CUDA speech server...", flush=True)
    result = subprocess.run([sys.executable, str(required[0])], cwd=project, check=False)
    if result.returncode:
        raise RuntimeError("CUDA configuration preparation failed. Check the message above; the full stack was not started.")
    models = ensure_cuda_server(project)
    if models == {QWEN_ID}:
        print("[CUDA] The existing server contains Qwen only. Qwen can run on CUDA; test other CUDA models after starting the multi-model server.", flush=True)
    print("[START] Running the normal scripts/start_all_models.py with Qwen TTS on CUDA.", flush=True)
    print("[START] Its usual local-port cleanup and cluster job submissions still apply.", flush=True)
    if models == MULTI_IDS:
        print("[TTS] CUDA: Qwen3, Kokoro, Chatterbox. CPU: Voxtral (GPU unverified).", flush=True)
    else:
        print("[TTS] CUDA: Qwen3. Other TTS models remain on CPU.", flush=True)
    result = subprocess.run([sys.executable, "-u", str(required[2])], cwd=project,
                            env=startup_environment(os.environ, models), check=False)
    if result.returncode:
        print(f"[START] start_all_models.py exited with code {result.returncode}. Check the startup output above.", file=sys.stderr, flush=True)
    return result.returncode


def main() -> int:
    if os.name != "nt":
        print("[ERROR] Run this launcher on your Windows computer.", file=sys.stderr)
        return 1
    try:
        return run(Path.cwd().resolve())
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("\n[STOPPED] Startup interrupted. Check any service windows that were already started.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
