r"""Prepare a separate, one-resident-model CUDA config using installed weights.

This does not edit either existing server config or start/stop any process.
Run the new server on the existing CUDA port after stopping the Qwen-only server.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.setup_audio_cpp_all_models import read_configuration
from scripts.setup_audio_cpp_cuda_qwen import write_config
from tts.audio_cpp_catalog import load_catalog

CPU_NAME = "server.json"
QWEN_NAME = "server-cuda-qwen3.json"
MULTI_NAME = "server-cuda-multi.json"
BREEZE_MULTI_NAME = "server-cuda-multi-breeze2.json"
BREEZE_NAME = "server-breeze2-cpu.json"
MODEL_IDS = ("kokoro", "chatterbox", "voxtral", "qwen3")


def build_multi_config(cpu: dict, cuda: dict, config_dir: Path) -> dict:
    if cuda.get("host") != "127.0.0.1" or cuda.get("backend") != "cuda" or cuda.get("port") != 8098:
        raise ValueError("The existing Qwen CUDA config must use 127.0.0.1:8098 and backend cuda.")
    source_entries = cpu.get("models")
    qwen_entries = cuda.get("models")
    if not isinstance(source_entries, list) or not isinstance(qwen_entries, list):
        raise ValueError("Both server configs must contain a models list.")
    catalog = load_catalog()
    selected = []
    for model_id in MODEL_IDS:
        spec = catalog[model_id]
        candidates = [e for e in (qwen_entries if model_id == "qwen3" else source_entries)
                      if isinstance(e, dict) and e.get("id") == spec.server_model]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one registered {model_id} entry; found {len(candidates)}.")
        entry = copy.deepcopy(candidates[0])
        if any(entry.get(key) != getattr(spec, key) for key in ("family", "task", "mode")):
            raise ValueError(f"{model_id} family, task or mode does not match the tutor catalog.")
        path = entry.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{model_id} has no model path.")
        path_obj = Path(path).expanduser()
        if not path_obj.is_absolute():
            path_obj = config_dir / path_obj
        path_obj = path_obj.resolve()
        if not path_obj.is_file():
            raise ValueError(f"{model_id} model file not found: {path_obj}")
        entry["path"] = str(path_obj)
        if model_id == "chatterbox":
            preset = entry.get("default_voice_preset")
            reference = preset.get("voice_ref") if isinstance(preset, dict) else None
            if not isinstance(reference, str) or not reference:
                raise ValueError("Chatterbox needs its existing reference WAV in default_voice_preset.")
            voice_path = Path(reference).expanduser()
            if not voice_path.is_absolute():
                voice_path = config_dir / voice_path
            voice_path = voice_path.resolve()
            if not voice_path.is_file():
                raise ValueError(f"Chatterbox reference WAV not found: {voice_path}")
            entry["default_voice_preset"]["voice_ref"] = str(voice_path)
        selected.append(entry)
    result = copy.deepcopy(cuda)
    result.update({"models": selected, "lazy_load": True, "max_loaded_models": 1})
    return result


def prepare(install_dir: Path) -> Path:
    root = install_dir.expanduser().resolve()
    cpu = read_configuration(root / CPU_NAME)
    qwen = read_configuration(root / QWEN_NAME)
    target = root / MULTI_NAME
    result = build_multi_config(cpu, qwen, root)
    # Existing custom configs are never overwritten; identical reruns are safe.
    write_config(target, result)
    # Keep the existing configuration intact. Breeze is optional: its large
    # download must not delay the rest of the tutor on a first installation.
    breeze_path = root / BREEZE_NAME
    if breeze_path.is_file():
        try:
            breeze = read_configuration(breeze_path)
            entries = [e for e in breeze.get("models", []) if isinstance(e, dict)
                       and e.get("id") == "streamtutor-breeze2"]
            if len(entries) != 1:
                raise ValueError("The Breeze configuration must contain exactly one Breeze model.")
            entry = copy.deepcopy(entries[0])
            spec = load_catalog()["breeze2"]
            if any(entry.get(key) != getattr(spec, key) for key in ("family", "task", "mode")):
                raise ValueError("The Breeze model does not match the tutor catalog.")
            model_path = Path(entry.get("path", "")).expanduser()
            if not model_path.is_absolute():
                model_path = root / model_path
            if not model_path.is_file():
                raise ValueError(f"Breeze model file not found: {model_path}")
            entry["path"] = str(model_path.resolve())
            extended = copy.deepcopy(result)
            extended["models"].append(entry)
            extended_target = root / BREEZE_MULTI_NAME
            write_config(extended_target, extended)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            print(f"[BREEZE] CUDA config unavailable: {exc}. The four-model config is unchanged.",
                  file=sys.stderr, flush=True)
        else:
            target = extended_target
    return target


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-dir", type=Path, default=Path.home() / "audio-cpp-streamtutor")
    args = parser.parse_args()
    try:
        path = prepare(args.install_dir)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print(f"[OK] Separate multi-model CUDA config: {path}")
    print("The CPU and Qwen-only configs are unchanged. Only one TTS model will stay resident.")
    print("Registration does not verify model loading, memory use, quality, or speed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
