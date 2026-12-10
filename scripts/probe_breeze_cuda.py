r"""Measure Breeze CUDA with Faster-Whisper active; restore paused services.

Run only while the tutor is idle and Faster-Whisper is the selected STT. This
temporarily stops only verified local Mega-ASR/Parakeet processes and unloads
idle models on the existing CUDA TTS server. It never cancels cluster jobs.
"""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path.home() / 'Desktop' / 'llmtutor'
INSTALL = Path.home() / 'audio-cpp-streamtutor'
PORT = 8100
RESERVE_MIB = 1024  # Headroom is a conservative heuristic, not a guarantee.
NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TARGETS = {
    8095: ('Mega-ASR', 'mega_asr_runtime', 'mega_asr_server:app'),
    8096: ('Parakeet', 'parakeet_runtime', 'parakeet_service.main:app'),
}
PS_QUERY = r'''
$ErrorActionPreference = 'Stop'
$rows = @()
foreach ($port in @(8095, 8096)) {
  $pids = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique)
  foreach ($id in $pids) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$id"
    $rows += [PSCustomObject]@{ port=$port; pid=$id; name=$process.Name; command=$process.CommandLine }
  }
}
ConvertTo-Json -InputObject @($rows) -Compress
'''


def ps_listeners() -> dict[int, dict]:
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', PS_QUERY],
                            capture_output=True, text=True, timeout=30, check=True)
    rows = json.loads(result.stdout)
    if not isinstance(rows, list):
        raise RuntimeError('Unexpected Windows listener information; nothing was stopped.')
    found = {}
    for row in rows:
        port = int(row['port'])
        if port in found:
            raise RuntimeError(f'Multiple listeners on port {port}; nothing was stopped.')
        name, _, module = TARGETS[port]
        command = row.get('command') or ''
        pattern = (r'^"?[^"\r\n]*python(?:w)?\.exe"?\s+-m\s+uvicorn\s+'
                   + re.escape(module) + r'\s+--host\s+127\.0\.0\.1\s+--port\s+'
                   + str(port) + r'\s*$')
        if not re.fullmatch(r'python(?:w)?\.exe', row.get('name') or '', re.IGNORECASE) or not re.fullmatch(pattern, command, re.IGNORECASE):
            raise RuntimeError(f'Unrecognized listener on {name} port {port}; nothing was stopped.')
        found[port] = row
    return found


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(('127.0.0.1', port))
            return True
        except OSError:
            return False


def request_json(url: str, *, post: bool = False, timeout: int = 5) -> dict:
    req = urllib.request.Request(url, data=b'' if post else None, method='POST' if post else 'GET')
    with NO_PROXY.open(req, timeout=timeout) as response:
        data = json.load(response)
    if not isinstance(data, dict):
        raise RuntimeError(f'Unexpected response from {url}')
    return data


def free_gpu_mib() -> int:
    result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=memory.free',
                             '--format=csv,noheader,nounits'], capture_output=True,
                            text=True, timeout=15, check=True)
    value = result.stdout.strip()
    if not value.isdigit():
        raise RuntimeError(f'Could not read GPU free memory: {value!r}')
    return int(value)


def restart_service(port: int) -> None:
    name, directory, module = TARGETS[port]
    if not port_free(port):
        print(f'[RESTORE] {name}: port {port} is already occupied; not starting a duplicate.', flush=True)
        return
    folder = ROOT / directory
    python = folder / '.venv' / 'Scripts' / 'python.exe'
    env = os.environ.copy()
    env['VIRTUAL_ENV'] = str(folder / '.venv')
    env['PATH'] = str(folder / '.venv' / 'Scripts') + os.pathsep + env.get('PATH', '')
    if port == 8096:
        env.update({'DEVICE': 'cuda', 'MODEL_PRECISION': 'fp16', 'TARGET_SR': '16000'})
    subprocess.Popen([str(python), '-m', 'uvicorn', module, '--host', '127.0.0.1', '--port', str(port)],
                     cwd=folder, env=env, creationflags=getattr(subprocess, 'CREATE_NEW_CONSOLE', 0))
    print(f'[RESTORE] {name} restarted; it may need time to load.', flush=True)


def windows_host() -> bool:
    return os.name == 'nt'


def main() -> int:
    if not windows_host():
        raise RuntimeError('Run this diagnostic on the Windows StreamTutor computer.')
    python = ROOT / '.venv' / 'Scripts' / 'python.exe'
    probe = ROOT / 'scripts' / 'probe_breeze_continuity.py'
    server = INSTALL / 'bin-cuda12.4-v0.9.7' / 'audiocpp_server.exe'
    config = INSTALL / 'server-breeze2-cpu.json'
    for path in (python, probe, server, config):
        if not path.is_file():
            raise RuntimeError(f'Missing {path}; nothing was stopped.')
    if not port_free(PORT):
        raise RuntimeError(f'Port {PORT} is already in use; nothing was stopped.')
    settings = json.loads(config.read_text(encoding='utf-8-sig'))
    entries = [item for item in settings.get('models', []) if isinstance(item, dict)
               and item.get('id') == 'streamtutor-breeze2']
    if len(entries) != 1 or tuple(entries[0].get(x) for x in ('family', 'task', 'mode')) != ('breeze_tts', 'tts', 'streaming'):
        raise RuntimeError('Breeze model configuration does not match; nothing was stopped.')
    weights = Path(entries[0].get('path', ''))
    if not weights.is_file():
        raise RuntimeError(f'Breeze weights are missing: {weights}; nothing was stopped.')
    entries[0] = {key: entries[0][key] for key in ('id', 'family', 'path', 'task', 'mode')}
    targets = ps_listeners()
    for port in targets:
        _, directory, _ = TARGETS[port]
        if not (ROOT / directory / '.venv' / 'Scripts' / 'python.exe').is_file():
            raise RuntimeError(f'Cannot restart the service on port {port}; nothing was stopped.')
    health = request_json('http://127.0.0.1:8098/health')
    listing = request_json('http://127.0.0.1:8098/v1/models')
    expected = {'streamtutor-tts', 'streamtutor-qwen3', 'streamtutor-chatterbox', 'streamtutor-voxtral'}
    models = listing.get('data')
    if (health.get('backend') != 'cuda' or health.get('status') != 'ok' or not isinstance(models, list)
            or {m.get('id') for m in models if isinstance(m, dict)} != expected):
        raise RuntimeError('Port 8098 is not the expected CUDA TTS server; nothing was stopped.')
    print('Select Faster-Whisper and make sure all tutor sessions are idle.', flush=True)
    print('This test pauses the unused Mega-ASR/Parakeet services and unloads idle CUDA voices.', flush=True)
    choice = input('Press Enter to test, or type Q and Enter to cancel: ').strip().lower()
    if choice:
        print('[CANCELLED] No services were changed.', flush=True)
        return 0

    stopped = []
    child = None
    exit_code = 1
    log_dir = Path(tempfile.mkdtemp(prefix='streamtutor-breeze-gpu-'))
    try:
        for port, row in targets.items():
            current = ps_listeners().get(port)
            if not current or current['pid'] != row['pid'] or current['command'] != row['command']:
                raise RuntimeError(f'The service on port {port} changed; stopping the test.')
            print(f'[PAUSE] {TARGETS[port][0]} (PID {row["pid"]}).', flush=True)
            os.kill(int(row['pid']), signal.SIGTERM)
            stopped.append(port)
        deadline = time.monotonic() + 15
        while any(not port_free(port) for port in stopped) and time.monotonic() < deadline:
            time.sleep(.5)
        if any(not port_free(port) for port in stopped):
            raise RuntimeError('A paused service still owns its port; stopping the test.')
        print('[GPU] Unloading idle models from the existing CUDA TTS server.', flush=True)
        request_json('http://127.0.0.1:8098/v1/tasks/unload_all_models', post=True, timeout=60)
        free = free_gpu_mib()
        model_mib = (weights.stat().st_size + 1024 * 1024 - 1) // (1024 * 1024)
        required = model_mib + RESERVE_MIB
        print(f'[GPU] Free: {free} MiB; model file: {model_mib} MiB; test threshold: {required} MiB.', flush=True)
        if free < required:
            print('[SKIP] Not enough free GPU memory for this conservative test; no Breeze model was loaded.', flush=True)
            return 2
        test_config = {'host': '127.0.0.1', 'port': PORT, 'backend': 'cuda', 'device': 0,
                       'threads': 4, 'lazy_load': True, 'max_loaded_models': 1, 'models': entries}
        path = log_dir / 'server.json'
        path.write_text(json.dumps(test_config, indent=2), encoding='utf-8')
        with (log_dir / 'server.out.log').open('w', encoding='utf-8') as out, \
             (log_dir / 'server.err.log').open('w', encoding='utf-8') as err:
            child = subprocess.Popen([str(server), '--config', str(path), '--no-ui'],
                                     cwd=server.parent, stdout=out, stderr=err)
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError(f'CUDA Breeze server exited with {child.returncode}; see logs.')
                try:
                    ready = request_json(f'http://127.0.0.1:{PORT}/health')
                    if ready.get('status') == 'ok' and ready.get('backend') == 'cuda':
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError('CUDA Breeze server did not become ready; see logs.')
            print('[TEST] Measuring a real Breeze synthesis on CUDA. This may take a few minutes.', flush=True)
            env = os.environ.copy()
            env.update({'AUDIOCPP_BREEZE2_BASE_URL': f'http://127.0.0.1:{PORT}', 'AUDIOCPP_IDLE_TIMEOUT_S': '900'})
            exit_code = subprocess.run([str(python), str(probe),
                                        '--output', str(log_dir / 'breeze-test.wav')],
                                       cwd=ROOT, env=env, check=False).returncode
            print(f'[TEST] Breeze probe exit code: {exit_code}.', flush=True)
            try:
                print(f'[GPU] Free after synthesis: {free_gpu_mib()} MiB.', flush=True)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f'[GPU] Could not query memory after test: {exc}', flush=True)
    finally:
        try:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f'[WARNING] Could not stop the temporary Breeze server: {exc}', file=sys.stderr, flush=True)
        for port in stopped:
            try:
                restart_service(port)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f'[RESTORE ERROR] {TARGETS[port][0]}: {exc}', file=sys.stderr, flush=True)
        print('[RESTORE] Previous CUDA voices reload on their next use.', flush=True)
        print(f'[LOGS] {log_dir}', flush=True)
    return exit_code


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\n[CANCELLED] Test interrupted; restoration was attempted.', flush=True)
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f'[ERROR] {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
