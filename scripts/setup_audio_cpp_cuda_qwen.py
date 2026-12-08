r"""Install an isolated audio.cpp CUDA server for benchmarking Qwen on Windows.

This does not replace the existing CPU binary, server config, or model weights.
The two pinned official CUDA release archives total about 1.08 GB.
"""
from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.setup_audio_cpp_all_models import Package, download, read_configuration

RELEASE = "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.7"
PACKAGES = (
    Package("CUDA binaries", "audio-v0.9.7-bin-windows-x64-cuda12.4.zip", 473504040,
            "441597172ea58ce1ff8d0b78e30e65dbc71897cb8d2abd6df0bc717e64120cce",
            f"{RELEASE}/audio-v0.9.7-bin-windows-x64-cuda12.4.zip"),
    Package("CUDA runtime", "audio-v0.9.7-cudart-windows-x64-cuda12.4.zip", 607273675,
            "4a4118d416c211671709c2237cd0ea3b8be4783f02ad894dff8571fabf4cc99a",
            f"{RELEASE}/audio-v0.9.7-cudart-windows-x64-cuda12.4.zip"),
)
BIN_DIR = "bin-cuda12.4-v0.9.7"
CONFIG_NAME = "server-cuda-qwen3.json"
MARKER = ".streamtutor-release.json"


def cuda_config(source: dict, source_path: Path, port: int) -> dict:
    if not 1024 <= port <= 65535:
        raise ValueError("The test port must be between 1024 and 65535.")
    entries = [row for row in source.get("models", [])
               if isinstance(row, dict) and row.get("id") == "streamtutor-qwen3"]
    if len(entries) != 1:
        raise ValueError("The CPU server config must contain exactly one streamtutor-qwen3 entry.")
    entry = dict(entries[0])
    if (entry.get("family"), entry.get("task"), entry.get("mode")) != ("qwen3_tts", "tts", "streaming"):
        raise ValueError("The registered Qwen entry must be qwen3_tts / tts / streaming.")
    weight = entry.get("path")
    if not isinstance(weight, str) or not weight:
        raise ValueError("The Qwen model path is missing from the CPU server config.")
    weight_path = Path(weight).expanduser()
    if not weight_path.is_absolute():
        weight_path = source_path.parent / weight_path
    weight_path = weight_path.resolve()
    if not weight_path.is_file():
        raise ValueError(f"The registered Qwen model is missing: {weight_path}")
    entry["path"] = str(weight_path)
    options = entry.get("session_options", {})
    if not isinstance(options, dict):
        raise ValueError("Qwen session_options must be a JSON object.")
    entry["session_options"] = {**options, "qwen3_tts.perf_mode": "cuda_perf"}
    return {"host": "127.0.0.1", "port": port, "backend": "cuda", "device": 0,
            "threads": 4, "lazy_load": True, "max_loaded_models": 1, "models": [entry]}


def _validate_archives(archives: list[Path]) -> int:
    total = 0
    names = set()
    for archive in archives:
        with zipfile.ZipFile(archive) as source:
            for entry in source.infolist():
                path = PurePosixPath(entry.filename)
                if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                        or any(":" in part for part in path.parts)
                        or stat.S_ISLNK(entry.external_attr >> 16)):
                    raise ValueError(f"Unexpected path in release archive: {entry.filename!r}")
                if not entry.is_dir():
                    key = entry.filename.casefold()
                    if key in names:
                        raise ValueError(f"Duplicate file in CUDA archives: {entry.filename!r}")
                    names.add(key)
                    total += entry.file_size
    return total


def install_archives(install_dir: Path, archives: list[Path]) -> Path:
    destination = install_dir / BIN_DIR
    marker = {package.name: package.sha256 for package in PACKAGES}
    if destination.exists():
        try:
            existing = json.loads((destination / MARKER).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Existing CUDA directory is unrecognized: {destination}. It was not changed.") from exc
        if existing != marker or not (destination / "audiocpp_server.exe").is_file():
            raise RuntimeError(f"Existing CUDA installation is incomplete or different: {destination}. It was not changed.")
        print(f"[REUSE] {destination}")
        return destination
    unpacked = _validate_archives(archives)
    free = shutil.disk_usage(install_dir).free
    if free < unpacked + 256 * 1024 * 1024:
        raise RuntimeError(f"Insufficient disk space for extraction: need {(unpacked + 256 * 1024 * 1024) / 1e9:.2f} GB free.")
    with tempfile.TemporaryDirectory(prefix=".cuda-setup-", dir=install_dir) as temporary:
        staging = Path(temporary) / "bin"
        staging.mkdir()
        for archive in archives:
            print(f"[EXTRACT] {archive.name}", flush=True)
            with zipfile.ZipFile(archive) as source:
                source.extractall(staging)
        if not (staging / "audiocpp_server.exe").is_file() or not list(staging.glob("cudart64_*.dll")):
            raise RuntimeError("The CUDA archives do not contain the expected executable and runtime DLL.")
        (staging / MARKER).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        # Rename rather than merge: an existing installation is never replaced.
        try:
            staging.rename(destination)
        except OSError as exc:
            raise RuntimeError(f"Could not publish the CUDA installation at {destination}; it was not overwritten.") from exc
    return destination


def write_config(path: Path, config: dict) -> None:
    encoded = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as output:
            output.write(encoded)
    except FileExistsError:
        try:
            existing = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Existing CUDA config is unreadable: {path}. It was not changed.") from exc
        if existing != config:
            raise RuntimeError(f"Existing CUDA config differs from this setup: {path}. It was not changed.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-dir", type=Path, default=Path.home() / "audio-cpp-streamtutor")
    parser.add_argument("--port", type=int, default=8098)
    args = parser.parse_args()
    try:
        root = args.install_dir.expanduser().resolve()
        cpu_config = root / "server.json"
        config = cuda_config(read_configuration(cpu_config), cpu_config, args.port)
        root.mkdir(parents=True, exist_ok=True)
        print("Preparing isolated Qwen CUDA test. Download size: 1.08 GB; existing CPU server is unchanged.", flush=True)
        archives = [download(package, root / package.name) for package in PACKAGES]
        install_archives(root, archives)
        config_path = root / CONFIG_NAME
        write_config(config_path, config)
        print(f"[OK] CUDA server configured: {config_path}")
        print("Start it with scripts\\start_audio_cpp_cuda_qwen.ps1, then run the Qwen probe on port 8098.")
        return 0
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
