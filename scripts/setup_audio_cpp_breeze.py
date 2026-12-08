"""Prepare an isolated, CPU-only BreezeTTS 2 server configuration.

The official, revision-pinned model is downloaded and checksum-verified with
the existing resumable installer. No existing audio.cpp configuration is edited.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.setup_audio_cpp_all_models import Package, download
from scripts.setup_audio_cpp_cuda_qwen import write_config

PACKAGE = Package(
    "breeze2", "streamtutor-breeze2-q4-56b3cc59.gguf", 3794800192,
    "56b3cc598b1f9220b6fb23dc9eaa098a9a1d0cc6604298a76faac79eef4824b8",
    "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/6f45df32f8fb283e4cfce3d3e1cb7688986fcbe6/Breeze-TTS-2-GGUF/breeze-tts-2-q4_0.gguf",
)
CONFIG_NAME = "server-breeze2-cpu.json"


def prepare(install_dir: Path) -> Path:
    root = install_dir.expanduser().resolve()
    required = (root / "bin" / "audiocpp_server.exe",
                root / "espeak-env" / "Scripts" / "python.exe")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("The existing audio.cpp CPU installation is incomplete: " + ", ".join(missing))
    weights = download(PACKAGE, root / "models" / PACKAGE.name)
    config = {
        "host": "127.0.0.1", "port": 8099, "backend": "cpu",
        "threads": 4, "lazy_load": True, "max_loaded_models": 1,
        "models": [{"id": "streamtutor-breeze2", "family": "breeze_tts",
                    "path": str(weights.resolve()), "task": "tts", "mode": "streaming"}],
    }
    target = root / CONFIG_NAME
    write_config(target, config)
    return target
