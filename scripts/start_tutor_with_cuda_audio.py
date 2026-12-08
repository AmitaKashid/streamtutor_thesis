r"""Start the tutor API with explicitly selected audio.cpp models on CUDA.

Run the multi-model CUDA server on port 8098 and the CPU server on port 8097.
First probe each extra GPU model. Example after probing Kokoro and Chatterbox:
    python scripts\start_tutor_with_cuda_audio.py --gpu-model kokoro --gpu-model chatterbox
Qwen always uses CUDA. Chatterbox's two visible selections share one model.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GPU_URL = "http://127.0.0.1:8098"
CPU_URL = "http://127.0.0.1:8097"
OPTIONS = ("kokoro", "chatterbox", "voxtral")
MODEL_IDS = ("kokoro", "chatterbox", "chatterbox_stream", "voxtral", "qwen3")


def configure_routes(selected: list[str]) -> tuple[str, ...]:
    requested = set(selected) | {"qwen3"}
    if not requested.issubset(set(OPTIONS) | {"qwen3"}):
        raise ValueError("Invalid GPU model selection.")
    if "chatterbox" in requested:
        requested.add("chatterbox_stream")
    os.environ["AUDIOCPP_BASE_URL"] = CPU_URL
    for model in MODEL_IDS:
        # A previous shell's model override must not silently change this
        # explicit startup profile; this affects only this process.
        os.environ.pop(f"AUDIOCPP_{model.upper()}_BASE_URL", None)
    for model in requested:
        os.environ[f"AUDIOCPP_{model.upper()}_BASE_URL"] = GPU_URL
    os.environ["AUDIOCPP_CAPTIONS"] = "acoustic"
    os.environ["AUDIOCPP_PLAYBACK_BUFFER"] = "auto"
    os.environ["AUDIOCPP_IDLE_TIMEOUT_S"] = "900"
    return tuple(model for model in MODEL_IDS if model in requested)


def check_routes(selected: tuple[str, ...], factory) -> None:
    for model in selected:
        engine = factory(model)
        if engine.cfg.base_url != GPU_URL:
            raise RuntimeError(f"{model} did not route to the configured CUDA server.")
        engine.load()
        if engine._server_backend != "cuda" or engine.buffer_segment_playback:
            raise RuntimeError(f"{model} did not use CUDA with immediate segment playback.")
        print(f"[PRECHECK] {model}: {engine.cfg.model} on {GPU_URL} (cuda)", flush=True)
    print("[PRECHECK] Model registration checked; loading, GPU memory and synthesis need a real probe.", flush=True)


def assert_port_available(port: int = 8001) -> None:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            pass
    except OSError:
        return
    raise RuntimeError(f"Port {port} is already listening. Stop the existing API in its own window first.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-model", action="append", choices=OPTIONS, default=[],
                        help="Route this previously probed model to CUDA; may be supplied more than once.")
    parser.add_argument("--check", action="store_true", help="Check routing and registration without starting the API.")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    try:
        if not args.check:
            assert_port_available()
        selected = configure_routes(args.gpu_model)
        from tts.audio_cpp_factory import build_audio_cpp_engine
        check_routes(selected, build_audio_cpp_engine)
        if args.check:
            return 0
        print(f"[PRECHECK] Other TTS models use {CPU_URL}; acoustic captions remain enabled.", flush=True)
        import task5_acceptance
        task5_acceptance.serve()
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
