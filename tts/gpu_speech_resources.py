"""Conservative, session-aware GPU sharing for the Windows desktop launcher.

Only verified local STT services may be paused; active sessions and established
connections prevent pausing. The policy never stops an unrelated listener.
A memory check is a heuristic, not a reservation against other GPU programs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import threading
import time


STT_PORTS = {"mega-asr": 8095, "parakeet": 8096}
CUDA_URL = "http://127.0.0.1:8098"
CPU_URL = "http://127.0.0.1:8099"
BREEZE_ID = "streamtutor-breeze2"
# Keep substantial headroom, while avoiding a CPU fallback for an 80 MiB
# fluctuation around the previous 1024 MiB heuristic. This is not a reservation.
BREEZE_RESERVE_MIB = 768


class WindowsSpeechHost:
    def __init__(self, project: Path, install: Path):
        self.project = project
        self.install = install
        # The diagnostic already validates PID, executable, module and port.
        from scripts import probe_breeze_cuda as probe
        self.probe = probe

    def _connections(self, ports):
        # Persistent/in-flight connections may belong to a client outside the
        # tutor. Refuse to stop a service when its port is in use.
        numbers = ','.join(str(int(port)) for port in ports)
        if not numbers:
            return {}
        command = (f"$ErrorActionPreference='Stop'; $p=@({numbers}); "
                   "$all=@(Get-NetTCPConnection -State Established -ErrorAction Stop); "
                   "$rows=@(foreach($n in $p) {{ "
                   "$c=@($all | Where-Object { $_.LocalPort -eq $n }); [PSCustomObject]@{port=$n; count=$c.Count} }); "
                   "ConvertTo-Json -InputObject $rows -Compress")
        result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                                capture_output=True, text=True, timeout=30, check=True)
        rows = json.loads(result.stdout)
        if not isinstance(rows, list) or len(rows) != len(ports):
            raise RuntimeError('Cannot establish whether the transcription services are idle.')
        return {int(row['port']): int(row['count']) for row in rows}

    def verify_server(self):
        # Unloading models is permitted only on the server/config installed by
        # this launcher, never merely because an HTTP port looks compatible.
        command = ("$ErrorActionPreference='Stop'; "
                   "$ids=@(Get-NetTCPConnection -LocalPort 8098 -State Listen -ErrorAction Stop | "
                   "Select-Object -ExpandProperty OwningProcess -Unique); "
                   "if($ids.Count -ne 1){throw 'Expected one CUDA listener'}; "
                   "$p=Get-CimInstance Win32_Process -Filter ('ProcessId='+$ids[0]); "
                   "[PSCustomObject]@{name=$p.Name; executable=$p.ExecutablePath; command=$p.CommandLine} | ConvertTo-Json -Compress")
        output = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                                capture_output=True, text=True, timeout=30, check=True)
        row = json.loads(output.stdout)
        server = self.install / 'bin-cuda12.4-v0.9.7' / 'audiocpp_server.exe'
        config = self.install / 'server-cuda-multi-breeze2.json'
        def normalized(value):
            return os.path.normcase(os.path.abspath(str(value)))
        parts = [part[1:-1] if len(part) >= 2 and part[0] == part[-1] == '"' else part
                 for part in shlex.split(row.get('command') or '', posix=False)]
        if (row.get('name', '').lower() != 'audiocpp_server.exe'
                or normalized(row.get('executable') or '') != normalized(server)
                or len(parts) != 4 or normalized(parts[0]) != normalized(server)
                or parts[1] != '--config' or normalized(parts[2]) != normalized(config)
                or parts[3] != '--no-ui'):
            raise RuntimeError('Port 8098 is not the launcher-managed Breeze CUDA server; nothing was stopped.')
        settings = json.loads(config.read_text(encoding='utf-8-sig'))
        if (settings.get('host') != '127.0.0.1' or settings.get('backend') != 'cuda'
                or settings.get('port') != 8098 or settings.get('max_loaded_models') != 1
                or settings.get('lazy_load') is not True):
            raise RuntimeError('The CUDA configuration is not the expected one-model configuration.')

    def pause_candidates(self):
        listeners = self.probe.ps_listeners()  # Rejects multiple/unrecognized processes.
        for port in listeners:
            _, directory, _ = self.probe.TARGETS[port]
            executable = self.project / directory / '.venv' / 'Scripts' / 'python.exe'
            if not executable.is_file():
                raise RuntimeError(f'Cannot restart the service on port {port}; it was not stopped.')
        if any(self._connections(list(listeners)).values()):
            raise RuntimeError('A transcription service has an active connection; it was not stopped.')
        return listeners

    def pause(self, port, row):
        current = self.probe.ps_listeners().get(port)
        if not current or current['pid'] != row['pid'] or current['command'] != row['command']:
            raise RuntimeError(f'The service on port {port} changed; it was not stopped.')
        if self._connections([port]).get(port, 1):
            raise RuntimeError(f'The service on port {port} became active; it was not stopped.')
        print(f'[GPU SHARING] Pausing unused STT on port {port}.', flush=True)
        os.kill(int(row['pid']), signal.SIGTERM)
        deadline = time.monotonic() + 15
        while not self.probe.port_free(port) and time.monotonic() < deadline:
            time.sleep(.25)
        if not self.probe.port_free(port):
            raise RuntimeError(f'The service on port {port} did not stop.')

    def _health(self, port):
        path = '/health' if port == 8095 else '/healthz'
        try:
            value = self.probe.request_json(f'http://127.0.0.1:{port}{path}', timeout=2)
            return (value.get('engine') == 'mega-asr' and value.get('ok') is True
                    if port == 8095 else value.get('status') == 'ok')
        except (OSError, ValueError, RuntimeError):
            return False

    def is_ready(self, port):
        return self._health(port)

    def ensure_service(self, port):
        if self._health(port):
            return
        if not self.probe.port_free(port):
            # A matching service may be starting, but never replace a listener.
            if port not in self.probe.ps_listeners():
                raise RuntimeError(f'Port {port} is occupied by an unrecognized service.')
        else:
            name, directory, module = self.probe.TARGETS[port]
            folder = self.project / directory
            python = folder / '.venv' / 'Scripts' / 'python.exe'
            if not python.is_file():
                raise RuntimeError(f'{name} is not installed at {python}.')
            env = os.environ.copy()
            env['VIRTUAL_ENV'] = str(folder / '.venv')
            env['PATH'] = str(folder / '.venv' / 'Scripts') + os.pathsep + env.get('PATH', '')
            if port == 8096:
                env.update({'DEVICE': 'cuda', 'MODEL_PRECISION': 'fp16', 'TARGET_SR': '16000'})
            subprocess.Popen([str(python), '-m', 'uvicorn', module, '--host', '127.0.0.1', '--port', str(port)],
                             cwd=folder, env=env, creationflags=getattr(subprocess, 'CREATE_NEW_CONSOLE', 0))
            print(f'[STT] Starting {name}; it may take time to load.', flush=True)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self._health(port):
                return
            time.sleep(.5)
        raise RuntimeError(f'STT on port {port} did not become ready; check its service window.')

    def models(self):
        data = self.probe.request_json(f'{CUDA_URL}/v1/models').get('data')
        if not isinstance(data, list):
            raise RuntimeError('CUDA audio.cpp did not return its model list.')
        return [item for item in data if isinstance(item, dict)]

    def unload(self):
        self.probe.request_json(f'{CUDA_URL}/v1/tasks/unload_all_models', post=True, timeout=60)

    def free_mib(self):
        return self.probe.free_gpu_mib()

    def required_mib(self):
        settings = json.loads((self.install / 'server-breeze2-cpu.json').read_text(encoding='utf-8-sig'))
        entries = [item for item in settings.get('models', [])
                   if isinstance(item, dict) and item.get('id') == BREEZE_ID]
        if len(entries) != 1:
            raise RuntimeError('Cannot identify the installed Breeze model.')
        path = Path(entries[0].get('path', ''))
        if not path.is_file():
            raise RuntimeError('The installed Breeze model file is missing.')
        return (path.stat().st_size + 1024 * 1024 - 1) // (1024 * 1024) + BREEZE_RESERVE_MIB


class SpeechResources:
    """Keep selected STT sessions safe while choosing a Breeze GPU or CPU route."""

    def __init__(self, host, server_lock, *, cuda_url=CUDA_URL, cpu_url=CPU_URL):
        self.host = host
        self.server_lock = server_lock
        self.cuda_url = cuda_url
        self.cpu_url = cpu_url
        self._lock = threading.RLock()
        self._sessions = {}  # owner -> (stt, tts, using_gpu_breeze, is_busy)
        self._paused = set()
        # A selection-time warmup is a provisional claim until the actual
        # request adopts it. The token prevents stale work undoing newer work.
        self._preparations = {}
        self._breeze_failed_until = 0.0

    def register(self, owner, is_busy):
        with self._lock:
            self._sessions[owner] = (None, None, False, is_busy)

    def _unload_if_breeze(self):
        if not self.server_lock.acquire(blocking=False):
            raise RuntimeError('The GPU speech server is busy. Wait for the current response to finish.')
        try:
            self.host.verify_server()
            loaded = self.host.models()
            if any(item.get('id') == BREEZE_ID and item.get('loaded') is True for item in loaded):
                self.host.unload()
        finally:
            self.server_lock.release()

    def _restore(self, ports):
        for port in sorted(ports):
            try:
                self.host.ensure_service(port)
                self._paused.discard(port)
            except Exception as exc:
                print(f'[STT RESTORE ERROR] Port {port}: {type(exc).__name__}: {exc}', flush=True)

    def select(self, owner, stt, tts, *, _preparing=False):
        with self._lock:
            old = self._sessions[owner]
            busy = old[3]()
            if busy and (old[0], old[1]) != (stt, tts):
                raise RuntimeError('Finish or interrupt the current response before switching speech models.')
            if not _preparing:
                self._preparations.pop(owner, None)
            # A second question must not release a route still used by the
            # current response, even if another session becomes active.
            if busy:
                if tts == 'breeze2':
                    return self.cuda_url if old[2] else self.cpu_url
                return None
            others = [value for key, value in self._sessions.items() if key != owner]
            if stt in STT_PORTS:
                if old[:2] == (stt, tts) and self.host.is_ready(STT_PORTS[stt]):
                    return self.cpu_url if tts == 'breeze2' else None
                if any(value[2] for value in others):
                    raise RuntimeError('Another tutor session is using Breeze on the GPU. Finish it before starting this transcription service.')
                if not self.server_lock.acquire(blocking=False):
                    raise RuntimeError('The GPU speech server is busy. Wait for the current response to finish.')
                try:
                    self._unload_if_breeze()
                    self.host.ensure_service(STT_PORTS[stt])
                    self._paused.discard(STT_PORTS[stt])
                    self._sessions[owner] = (stt, tts, False, old[3])
                finally:
                    self.server_lock.release()
                return self.cpu_url if tts == 'breeze2' else None

            if tts != 'breeze2':
                self._sessions[owner] = (stt, tts, False, old[3])
                return None

            if time.monotonic() < self._breeze_failed_until:
                self._sessions[owner] = (stt, tts, False, old[3])
                print('[BREEZE] Recent CUDA preparation failed; temporarily using the slower CPU route.', flush=True)
                return self.cpu_url

            if any(value[0] in STT_PORTS for value in others):
                self._sessions[owner] = (stt, tts, False, old[3])
                print('[BREEZE] Another session uses GPU transcription; using the slower CPU route.', flush=True)
                return self.cpu_url
            if any(value[3]() for value in others):
                self._sessions[owner] = (stt, tts, False, old[3])
                print('[BREEZE] Another session is active; using the slower CPU route.', flush=True)
                return self.cpu_url
            if old[:3] == (stt, tts, True):
                return self.cuda_url
            if not self.server_lock.acquire(blocking=False):
                self._sessions[owner] = (stt, tts, False, old[3])
                print('[BREEZE] GPU speech server is busy; using the slower CPU route.', flush=True)
                return self.cpu_url
            try:
                self.host.verify_server()
                candidates = self.host.pause_candidates()
                for port, row in candidates.items():
                    self._paused.add(port)  # Journal before signalling, even if waiting fails.
                    self.host.pause(port, row)
                models = self.host.models()
                breeze_loaded = any(item.get('id') == BREEZE_ID and item.get('loaded') is True for item in models)
                if not breeze_loaded and any(item.get('loaded') is True for item in models):
                    self.host.unload()
                free = self.host.free_mib()
                required = 512 if breeze_loaded else self.host.required_mib()
                if free < required:
                    if breeze_loaded:
                        self.host.unload()
                    raise RuntimeError(f'GPU free memory {free} MiB is below the {required} MiB safety threshold')
                self._sessions[owner] = (stt, tts, True, old[3])
                print(f'[BREEZE] CUDA selected; {free} MiB free before synthesis.', flush=True)
                return self.cuda_url
            except Exception as exc:
                print(f'[BREEZE] CUDA unavailable ({exc}); using the slower CPU route.', flush=True)
                # Do not restart GPU transcription on top of a resident Breeze
                # model or unload a model another session has selected.
                if self._paused and not any(value[2] for value in others):
                    try:
                        self._unload_if_breeze()
                    except Exception as unload_exc:
                        print(f'[STT] Restore deferred: {unload_exc}', flush=True)
                    else:
                        self._restore(set(self._paused))
                self._sessions[owner] = (stt, tts, False, old[3])
                return self.cpu_url
            finally:
                self.server_lock.release()

    def prepare_breeze(self, owner, stt, token, cancelled):
        """Reserve the proven GPU route for an idle selection-time warmup."""
        with self._lock:
            if cancelled.is_set() or owner not in self._sessions:
                return False
            self.cancel_preparation(owner)
            previous = self._sessions[owner]
            if stt != 'faster-whisper' or (previous[0] not in (None, stt)):
                return False
            if previous[3]():
                return None  # Transient capture or speech: retry while idle.
            try:
                route = self.select(owner, stt, 'breeze2', _preparing=True)
            except RuntimeError as exc:
                if str(exc).startswith('Finish or interrupt the current response'):
                    return None
                raise
            if route != self.cuda_url or cancelled.is_set():
                self._sessions[owner] = previous
                return False
            self._preparations[owner] = (token, previous[:3])
            return True

    def cancel_preparation(self, owner, token=None):
        with self._lock:
            saved = self._preparations.get(owner)
            if saved is None or (token is not None and saved[0] != token):
                return
            self._preparations.pop(owner, None)
            current = self._sessions.get(owner)
            if current is not None:
                self._sessions[owner] = (*saved[1], current[3])

    def fail_preparation(self, owner, token):
        """Avoid repeatedly sending real turns to a failing CUDA model."""
        with self._lock:
            saved = self._preparations.get(owner)
            if saved is not None and saved[0] == token:
                self._breeze_failed_until = time.monotonic() + 60.0
                self.cancel_preparation(owner, token)

    def release(self, owner):
        def finish():
            while True:
                with self._lock:
                    entry = self._sessions.get(owner)
                    if entry is None:
                        return
                    if not entry[3]():
                        del self._sessions[owner]
                        self._preparations.pop(owner, None)
                        return
                time.sleep(.2)
        threading.Thread(target=finish, name='speech-resource-release', daemon=True).start()

    def close(self):
        with self._lock:
            if any(entry[3]() for entry in self._sessions.values()):
                print('[STT] Some speech work is still active; paused services can be started on next selection.', flush=True)
                return
            if not self.server_lock.acquire(blocking=False):
                print('[STT] GPU speech is still active; restoration is deferred.', flush=True)
                return
            try:
                try:
                    self._unload_if_breeze()
                except Exception as exc:
                    print(f'[STT] Could not release Breeze GPU memory: {exc}', flush=True)
                    return
                self._restore(set(self._paused))
            finally:
                self.server_lock.release()
