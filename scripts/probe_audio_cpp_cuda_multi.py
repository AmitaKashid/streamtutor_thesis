r"""Probe selected models on the multi-model CUDA server, one at a time.

Run only while the tutor is idle: this unloads idle CUDA TTS models to measure
free GPU memory. CPU TTS, STT services, LLM jobs and tunnels are not stopped.
The conservative VRAM guard is a heuristic, not an exact model-memory estimate.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tts.audio_cpp_catalog import load_catalog

SERVER = "http://127.0.0.1:8098"
OPTIONS = ("kokoro", "chatterbox", "voxtral")
RESERVE_MIB = 256


def gpu_free_mib() -> int:
    result = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    values = result.stdout.strip().splitlines()
    if len(values) != 1 or not values[0].strip().isdigit():
        raise RuntimeError("Could not read free memory for GPU 0 from nvidia-smi.")
    return int(values[0].strip())


def inspect_server(client, catalog) -> dict:
    health = client.get(f"{SERVER}/health"); health.raise_for_status()
    if health.json().get("status") != "ok" or health.json().get("backend") != "cuda":
        raise RuntimeError("The server on 8098 is not a healthy CUDA audio.cpp server.")
    response = client.get(f"{SERVER}/v1/models"); response.raise_for_status()
    payload = response.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise RuntimeError("CUDA server did not return a model list.")
    entries = {item.get("id"): item for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)}
    expected = {catalog[name].server_model for name in (*OPTIONS, "qwen3")}
    if set(entries) != expected or any(entry.get("task") != "tts" for entry in entries.values()):
        raise RuntimeError("Port 8098 does not contain exactly the expected four TTS models; nothing was unloaded.")
    return entries


def can_try_model(weight_path: Path, free_mib: int, reserve_mib: int = RESERVE_MIB) -> tuple[bool, int]:
    size = weight_path.stat().st_size
    estimated_mib = (size + 1024 * 1024 - 1) // (1024 * 1024)
    return free_mib >= estimated_mib + reserve_mib, estimated_mib


def run_probe(model: str) -> int:
    env = os.environ.copy()
    env["AUDIOCPP_BASE_URL"] = SERVER
    env[f"AUDIOCPP_{model.upper()}_BASE_URL"] = SERVER
    env["AUDIOCPP_IDLE_TIMEOUT_S"] = "900"
    output = Path(tempfile.gettempdir()) / f"streamtutor-{model}-cuda-{uuid.uuid4().hex[:8]}.wav"
    completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "probe_audio_cpp.py"),
                                "--model", model, "--output", str(output)],
                               cwd=ROOT, env=env, check=False)
    return completed.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=OPTIONS, default=list(OPTIONS))
    args = parser.parse_args(argv)
    catalog = load_catalog()
    tested = list(dict.fromkeys(args.models))
    successes, skipped, failed = [], [], []
    attempted_unload = False
    error = False
    try:
        with httpx.Client(timeout=30.0, trust_env=False) as client:
            entries = inspect_server(client, catalog)
            print("[INFO] Probing while idle: CUDA TTS models are unloaded between tests and Qwen is warmed afterward.", flush=True)
            for model in tested:
                entry = entries[catalog[model].server_model]
                for key in ("family", "task", "mode"):
                    if entry.get(key) != getattr(catalog[model], key):
                        raise RuntimeError(f"{model} has incompatible {key} on the CUDA server.")
                # The endpoint waits for active inference and releases only this
                # server's idle TTS models. It does not stop any process.
                # Even a timed-out request may have unloaded Qwen on the server.
                attempted_unload = True
                response = client.post(f"{SERVER}/v1/tasks/unload_all_models")
                response.raise_for_status()
                free = gpu_free_mib()
                path = Path(str(entry.get("path") or ""))
                if not path.is_file():
                    raise RuntimeError(f"Cannot inspect the local model file for {model}: {path}")
                safe, size = can_try_model(path, free)
                if not safe:
                    print(f"[SKIP] {model}: {free} MiB free, {size} MiB model file, {RESERVE_MIB} MiB reserve. "
                          "This conservative check does not establish exact GPU memory use.", flush=True)
                    skipped.append(model)
                    continue
                print(f"[TEST] {model}: {free} MiB free; running format check and warm synthesis.", flush=True)
                result = run_probe(model)
                if result == 0:
                    print(f"[PASS] {model}: CUDA synthesis succeeded; review RTF and listen separately.", flush=True)
                    successes.append(model)
                else:
                    print(f"[FAIL] {model}: CUDA synthesis returned {result}.", flush=True)
                    failed.append(model)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, httpx.HTTPError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        error = True
    finally:
        if attempted_unload:
            print("[RESTORE] Warming Qwen on CUDA for the next tutor request.", flush=True)
            try:
                result = run_probe("qwen3")
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"[WARNING] Qwen warm-up could not run: {exc}", file=sys.stderr)
                result = 1
            if result != 0:
                print("[WARNING] Qwen warm-up failed. Check or restart the CUDA server.", file=sys.stderr)
                failed.append("qwen3")
    if error:
        return 1
    print(f"[RESULT] passed={','.join(successes) or '-'} skipped={','.join(skipped) or '-'} failed={','.join(failed) or '-'}")
    print("Only route a model to CUDA after its probe succeeds and its output/latency are acceptable.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
