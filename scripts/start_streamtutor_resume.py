"""Start StreamTutor without cancelling existing Slurm jobs.

Run from the project directory with its virtual-environment Python. The normal
startup command must first be stopped if it is still waiting for a Slurm job.
This process reuses existing legacy jobs, submits only missing ones, and
connects each endpoint when ready. It starts Phase 2 with --reuse-stack.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path.cwd()
POLL_SECONDS = 12
BREEZE_PORT = 8099
BREEZE_URL = f"http://127.0.0.1:{BREEZE_PORT}"
LOGGED = {}
LOG_LOCK = threading.Lock()
SUBMIT_LOCK = threading.Lock()
DEPLOYED_SCRIPTS = None
OPEN_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# This is the same legacy job/model/port mapping as the normal launcher.
LEGACY = (
    ("Gemma legacy", "llmtutor_gemma", "gemma4_26b_q3", 8002),
    ("Llama", "llmtutor_llama", "llama3_8b_q4", 8000),
    ("Qwen legacy", "llmtutor_qwen_llm", "qwen3_5_9b_q6", 8003),
    ("FARE judge", "llmtutor_judge", "fare_20b_q4", 8004),
)


def log_change(key, message):
    with LOG_LOCK:
        if LOGGED.get(key) != message:
            LOGGED[key] = message
            print(message, flush=True)


def json_at(port, path="/health", timeout=2):
    with OPEN_NO_PROXY.open(f"http://127.0.0.1:{port}{path}", timeout=timeout) as response:
        return json.load(response)


def healthy(port, path="/health", field="status", expected="ok"):
    try:
        value = json_at(port, path)
        return isinstance(value, dict) and value.get(field) == expected
    except (OSError, ValueError, TypeError, urllib.error.URLError):
        return False


def is_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def new_window(argv, *, cwd=ROOT, env=None):
    # Each argv item is a separate, single-quoted PowerShell argument.
    command = "& " + " ".join(ps_quote(arg) for arg in argv)
    return subprocess.Popen(
        ["powershell.exe", "-NoExit", "-NoProfile", "-Command", command],
        cwd=str(cwd), env=env, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
    )


def start_local(label, port, argv, *, cwd=ROOT, env=None,
                path="/health", field="status", expected="ok"):
    if healthy(port, path, field, expected):
        print(f"[REUSE] {label} is responding on port {port}.", flush=True)
        return None
    if not is_free(port):
        print(f"[WAIT] {label}: port {port} is occupied. No process was stopped.", flush=True)
        return None
    print(f"[START] {label}; keep its window open.", flush=True)
    return new_window(argv, cwd=cwd, env=env)


def load_fast_helper():
    helper = Path(__file__).resolve().with_name("start_streamtutor_fast.py")
    if not helper.is_file():
        raise RuntimeError(f"Expected the companion launcher at {helper}")
    spec = importlib.util.spec_from_file_location("streamtutor_fast_existing", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {helper}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_audio_routes():
    # Reuse the same inspected routing and safe server startup as the prior
    # launcher. Do not call its run() function (that runs the old cleanup).
    try:
        helper = load_fast_helper()
        from scripts.prepare_audio_cpp_cuda_multi import prepare
        config_path = prepare(Path.home() / "audio-cpp-streamtutor")
        print(f"[CUDA] Prepared configuration: {config_path}", flush=True)
        models = helper.ensure_cuda_server(ROOT, config_path=config_path)
        env = helper.startup_environment(os.environ, models)
        if helper.MULTI_IDS.issubset(models):
            print("[TTS] CUDA: Qwen3, Kokoro, Chatterbox; CPU: Voxtral.", flush=True)
        else:
            print("[TTS] CUDA: Qwen3; CPU: other models.", flush=True)
        env["STREAMTUTOR_BREEZE_CPU_URL"] = BREEZE_URL
        if helper.BREEZE_ID in models:
            env["AUDIOCPP_BREEZE2_BASE_URL"] = helper.CUDA_URL
            env["STREAMTUTOR_MANAGED_BREEZE"] = "1"
            print("[BREEZE] CUDA is registered; GPU resources will be checked when selected.", flush=True)
        else:
            env["AUDIOCPP_BREEZE2_BASE_URL"] = BREEZE_URL
            env.pop("STREAMTUTOR_MANAGED_BREEZE", None)
            print("[BREEZE] CPU route selected. Restart the launcher after Breeze installation to enable CUDA.", flush=True)
        return env
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[TTS] CUDA setup unavailable: {exc}. Using CPU TTS for now.", flush=True)
        env = os.environ.copy()
        env.pop("STREAMTUTOR_MANAGED_BREEZE", None)
        for model in ("KOKORO", "CHATTERBOX", "CHATTERBOX_STREAM", "VOXTRAL", "QWEN3"):
            env.pop(f"AUDIOCPP_{model}_BASE_URL", None)
        env.update({"AUDIOCPP_BASE_URL": "http://127.0.0.1:8097",
                    "AUDIOCPP_CAPTIONS": "acoustic", "AUDIOCPP_PLAYBACK_BUFFER": "auto",
                    "AUDIOCPP_IDLE_TIMEOUT_S": "900", "AUDIOCPP_BREEZE2_BASE_URL": BREEZE_URL})
        return env


def breeze_server_ready():
    """Only reuse a CPU audio.cpp server with the expected Breeze registration."""
    health = json_at(BREEZE_PORT)
    if health.get("status") != "ok" or health.get("backend") != "cpu":
        return False
    entries = json_at(BREEZE_PORT, "/v1/models").get("data", [])
    if not isinstance(entries, list):
        return False
    return any(isinstance(entry, dict)
               and (entry.get("id"), entry.get("family"), entry.get("task"), entry.get("mode"))
               == ("streamtutor-breeze2", "breeze_tts", "tts", "streaming")
               for entry in entries)


def prepare_breeze_server(env):
    """Install Breeze in the background without delaying the rest of the stack."""
    from scripts.setup_audio_cpp_breeze import prepare

    def reusable():
        try:
            return breeze_server_ready()
        except (OSError, ValueError, TypeError, AttributeError, urllib.error.URLError):
            return False

    try:
        if not is_free(BREEZE_PORT):
            if reusable():
                print("[BREEZE] Reusing the configured CPU speech server on port 8099.", flush=True)
            else:
                print("[BREEZE] Port 8099 is occupied by another or unready service; nothing was stopped.", flush=True)
            return
        print("[BREEZE] Preparing the 3.79 GB research/non-commercial model in the background.", flush=True)
        config = prepare(Path.home() / "audio-cpp-streamtutor")
        # Recheck after the potentially long download; never replace a listener.
        if not is_free(BREEZE_PORT):
            if reusable():
                print("[BREEZE] Reusing the configured CPU speech server on port 8099.", flush=True)
            else:
                print("[BREEZE] Port 8099 became occupied during setup; nothing was stopped.", flush=True)
            return
        script = ROOT / "scripts" / "start_audio_cpp_windows.ps1"
        new_window(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                    "-ConfigPath", str(config)], env=env)
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if reusable():
                print("[BREEZE] Registered on CPU. Refresh the browser to see BreezeTTS 2; "
                      "model loading and synthesis still need a real test.", flush=True)
                return
            time.sleep(0.5)
        print("[BREEZE] The server did not become ready; check its window for errors.", flush=True)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[BREEZE] Setup failed: {exc}. Other services can still be used. "
              "Relaunch to retry.", file=sys.stderr, flush=True)


def read_job(cluster, job_id):
    if not str(job_id).isdigit():
        raise RuntimeError(f"Invalid Slurm job ID: {job_id!r}")
    data = cluster.ssh(f"squeue -h -j {job_id} -o '%i|%T|%N|%R'")
    if not data:
        return None
    rows = [row.split("|", 3) for row in data.splitlines() if row.strip()]
    if len(rows) != 1 or len(rows[0]) != 4 or rows[0][0] != str(job_id):
        raise RuntimeError(f"Unexpected Slurm status for {job_id}: {data!r}")
    return rows[0][1:]


def verify_remote_server(cluster, model, port, job_id, node):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", node):
        return False
    prefix = f'"$HOME/llmtutor/runtime/{model}'
    markers = cluster.ssh(
        f'cat {prefix}.jobid" {prefix}.host" {prefix}.port" 2>/dev/null'
    ).splitlines()
    if (len(markers) != 3 or markers[0].strip() != str(job_id)
            or markers[1].strip().split(".")[0].lower() != node.split(".")[0].lower()
            or markers[2].strip() != str(port)):
        return False
    reply = cluster.ssh(
        f"curl --noproxy '*' -fsS --connect-timeout 3 --max-time 5 http://{node}:{port}/health"
    )
    payload = json.loads(reply)
    return isinstance(payload, dict) and payload.get("status") == "ok"


def tunnel_command(cluster, port, node):
    return ["ssh", "-N", "-T", "-i", str(cluster.KEY), "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
            "-L", f"127.0.0.1:{port}:{node}:{port}", f"{cluster.USER}@{cluster.LOGIN}"]


def ensure_legacy_job(cluster, spec):
    """Reuse a unique active job; submit only when a repeat check finds none."""
    global DEPLOYED_SCRIPTS
    label, job_name, model, port = spec
    current = cluster.jobs(job_name)
    if current:
        return current[0][0]
    with SUBMIT_LOCK:
        current = cluster.jobs(job_name)
        if current:
            return current[0][0]
        if DEPLOYED_SCRIPTS is None:
            from scripts.remote_llm_deploy import prepare_remote_scripts

            def copy_remote(local, remote):
                subprocess.run(
                    ["scp", "-i", str(cluster.KEY), "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                     str(local), f"{cluster.USER}@{cluster.LOGIN}:{remote}"],
                    stdin=subprocess.DEVNULL, check=True, timeout=120,
                )

            DEPLOYED_SCRIPTS = prepare_remote_scripts(ROOT, cluster.ssh, copy_remote)
        server_rel, job_rel = DEPLOYED_SCRIPTS
        options = f"--parsable --job-name={shlex.quote(job_name)} --export=ALL"
        if model == "fare_20b_q4":
            options += " --partition=gpu46GB"
        runtime = " --n-ctx 4096 --max-new-tokens 768" if model == "llama3_8b_q4" else ""
        command = (f"cd ~/llmtutor && STREAMTUTOR_REMOTE_SERVER={shlex.quote(server_rel)} "
                   f"sbatch {options} {shlex.quote(job_rel)} {shlex.quote(model)} {port}{runtime}")
        job_id = cluster.ssh(command).split(";", 1)[0].strip()
        if not job_id.isdigit():
            raise RuntimeError(f"Unexpected submission response for {label}: {job_id!r}")
        print(f"[SUBMITTED] {label}: job {job_id}.", flush=True)
        return job_id


def watch_legacy(cluster, spec):
    label, job_name, model, port = spec
    try:
        job_id = ensure_legacy_job(cluster, spec)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        log_change(job_name, f"[UNAVAILABLE] {label}: could not inspect jobs: {exc}")
        return

    tunnel = None
    while True:
        try:
            state = read_job(cluster, job_id)
            if state is None:
                log_change(job_name, f"[UNAVAILABLE] {label}: job {job_id} is no longer in the queue. Check its cluster logs.")
                return
            status, node, reason = state
            if status != "RUNNING":
                log_change(job_name, f"[QUEUE] {label}: job {job_id}, {status}, reason={reason}.")
            elif healthy(port):
                log_change(job_name, f"[READY] {label}: localhost:{port} is responding; job {job_id} on {node}.")
            elif not is_free(port):
                log_change(job_name, f"[WAIT] {label}: localhost:{port} is occupied but not healthy; no process was stopped.")
            elif tunnel is not None and tunnel.poll() is None:
                log_change(job_name, f"[WAIT] {label}: tunnel is connecting on port {port}.")
            elif verify_remote_server(cluster, model, port, job_id, node):
                # Track the SSH process itself, not a PowerShell wrapper that
                # stays open after SSH exits; this allows reconnecting later.
                tunnel = subprocess.Popen(
                    tunnel_command(cluster, port, node), cwd=str(ROOT),
                    creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
                )
                log_change(job_name, f"[CONNECT] {label}: job {job_id} on {node}; opening localhost:{port}.")
            else:
                log_change(job_name, f"[LOADING] {label}: job {job_id} on {node}; waiting for the server.")
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            log_change(job_name, f"[WAIT] {label}: {type(exc).__name__}: {exc}")
        time.sleep(POLL_SECONDS)


def watch_judge_and_start_api(env):
    process = None
    while True:
        if healthy(8001, field="ok", expected=True):
            log_change("api", "[READY] Frontend API is responding on port 8001.")
        elif not is_free(8001):
            log_change("api", "[WAIT] Frontend API: port 8001 is occupied but not healthy; no process was stopped.")
        elif process is not None and process.poll() is None:
            log_change("api", "[WAIT] Frontend API is starting; check its window for errors.")
        elif process is not None:
            log_change("api", "[ERROR] Frontend API exited. Check its window; it will not be restarted automatically.")
            return
        else:
            process = new_window([sys.executable, "-u", str(ROOT / "task5_acceptance.py"), "serve"], env=env)
            log_change("api", "[START] Frontend API; eligible evaluations queue while FARE is unavailable.")
        time.sleep(POLL_SECONDS)


def venv_env(env, directory):
    result = env.copy()
    venv = directory / ".venv"
    result["VIRTUAL_ENV"] = str(venv)
    result["PATH"] = str(venv / "Scripts") + os.pathsep + result.get("PATH", "")
    return result


def start_local_services(env):
    # Start local services independently of pending model jobs.
    cpu_script = ROOT / "scripts" / "start_audio_cpp_windows.ps1"
    start_local("audio.cpp CPU TTS", 8097,
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(cpu_script)],
                env=env)
    if env.get("STREAMTUTOR_MANAGED_BREEZE") == "1":
        print("[STT] Mega-ASR and Parakeet start when selected, preserving GPU memory for Breeze.", flush=True)
    else:
        mega = ROOT / "mega_asr_runtime"
        start_local("Mega-ASR", 8095,
                    [mega / ".venv" / "Scripts" / "python.exe", "-m", "uvicorn", "mega_asr_server:app",
                     "--host", "127.0.0.1", "--port", "8095"], cwd=mega, env=venv_env(env, mega),
                    field="engine", expected="mega-asr")
        parakeet = ROOT / "parakeet_runtime"
        para_env = venv_env(env, parakeet)
        para_env.update({"DEVICE": "cuda", "MODEL_PRECISION": "fp16", "TARGET_SR": "16000"})
        start_local("Parakeet", 8096,
                    [parakeet / ".venv" / "Scripts" / "python.exe", "-m", "uvicorn", "parakeet_service.main:app",
                     "--host", "127.0.0.1", "--port", "8096"], cwd=parakeet, env=para_env, path="/healthz")
    if is_free(3000):
        print("[START] Frontend; keep its window open.", flush=True)
        new_window(["npm.cmd", "run", "dev"], cwd=ROOT / "frontend", env=env)
    else:
        print("[REUSE] Port 3000 is occupied. No process was stopped; verify it is the StreamTutor frontend.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-only', action='store_true',
                        help='Start only the API with normal audio routes; reuse the running supervisor')
    args = parser.parse_args()
    if os.name != "nt":
        raise RuntimeError("Run this launcher on Windows.")
    required = ("frontend_api.py", "task5_acceptance.py", "scripts/start_all_models.py",
                "scripts/start_audio_cpp_windows.ps1", "scripts/prepare_audio_cpp_cuda_multi.py",
                "frontend/package.json", "mega_asr_runtime/.venv/Scripts/python.exe",
                "parakeet_runtime/.venv/Scripts/python.exe")
    missing = [item for item in required if not (ROOT / item).is_file()]
    if missing:
        raise RuntimeError("Run from the llmtutor folder. Missing files: " + ", ".join(missing))
    sys.path.insert(0, str(ROOT))
    if args.api_only:
        env = prepare_audio_routes()
        if healthy(8001, field="ok", expected=True):
            print("[REUSE] Frontend API is already responding on port 8001.", flush=True)
            return
        if not is_free(8001):
            raise RuntimeError("Port 8001 is occupied but not healthy; no process was stopped.")
        print("[START] Frontend API; eligible evaluations queue while FARE is unavailable. Keep this window open.", flush=True)
        result = subprocess.run([sys.executable, '-u', str(ROOT / 'task5_acceptance.py'), 'serve'],
                                cwd=str(ROOT), env=env, check=False)
        if result.returncode:
            raise RuntimeError(f"Frontend API exited with code {result.returncode}.")
        return
    from scripts import start_all_models as cluster

    # Refuse duplicate supervisors. No existing process is stopped.
    supervisor = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        supervisor.bind(("127.0.0.1", 18762))
        supervisor.listen(1)
    except OSError as exc:
        supervisor.close()
        raise RuntimeError("Resume supervisor port 18762 is occupied; check whether it is already running.") from exc

    print("[RESUME] Existing jobs are reused; only missing jobs may be submitted. No jobs are cancelled.", flush=True)
    print("[RESUME] The thinking-model launcher may also submit missing thinking jobs.", flush=True)
    env = prepare_audio_routes()
    start_local_services(env)
    threading.Thread(target=prepare_breeze_server, args=(env,), daemon=True).start()
    for spec in LEGACY:
        threading.Thread(target=watch_legacy, args=(cluster, spec), daemon=True).start()
    threading.Thread(target=watch_judge_and_start_api, args=(env,), daemon=True).start()
    print("[START] Connecting thinking-model jobs independently; keep that window open.", flush=True)
    new_window([sys.executable, "-u", str(ROOT / "scripts" / "start_all_models.py"),
                "--reuse-stack", "--wait-seconds", "14400"], env=env)
    print("[WEB] Open http://localhost:3000 once the frontend is ready.", flush=True)
    print("[WEB] FARE may remain queued; select a tutor model after its endpoint is ready.", flush=True)
    print("[RESUME] Keep this window and the service windows open.", flush=True)
    try:
        while True:
            time.sleep(60)
    finally:
        supervisor.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOPPED] Monitor stopped; existing jobs and service windows were not stopped.", flush=True)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
