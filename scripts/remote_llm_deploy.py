"""Publish the exact legacy LLM server and batch script under versioned names.

The caller supplies SSH and SCP functions. No existing remote path is replaced;
the normal stack launcher still decides whether to restart the Slurm jobs.
"""
from __future__ import annotations

import hashlib
import shlex
import tempfile
import uuid
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _remote_hash(ssh, relative: str) -> str | None:
    name = shlex.quote(relative)
    result = ssh(f"cd ~/llmtutor && if test -f {name}; then sha256sum {name}; fi")
    if not result:
        return None
    digest = result.split()[0].lower()
    if len(digest) != 64 or any(ch not in '0123456789abcdef' for ch in digest):
        raise RuntimeError(f"Unexpected checksum response for remote file {relative}.")
    return digest


def _publish(local: Path, relative: str, expected: str, ssh, copy) -> None:
    current = _remote_hash(ssh, relative)
    if current is not None:
        if current != expected:
            raise RuntimeError(f"Existing remote file {relative} has different contents; it was not changed.")
        print(f"[CLUSTER] Reusing verified {relative}.", flush=True)
        return
    temp = f"{relative}.upload-{uuid.uuid4().hex}"
    try:
        copy(local, f"llmtutor/{temp}")
        if _remote_hash(ssh, temp) != expected:
            raise RuntimeError(f"Uploaded remote file {relative} failed its SHA-256 check.")
        ssh(f"cd ~/llmtutor && mv -n {shlex.quote(temp)} {shlex.quote(relative)}")
        if _remote_hash(ssh, relative) != expected:
            raise RuntimeError(f"Published remote file {relative} failed its SHA-256 check.")
        print(f"[CLUSTER] Published verified {relative}.", flush=True)
    finally:
        try:
            ssh(f"cd ~/llmtutor && rm -f {shlex.quote(temp)}")
        except Exception as exc:
            print(f"[CLUSTER] Could not remove temporary upload {temp}: {type(exc).__name__}", flush=True)


def prepare_remote_scripts(project: Path, ssh, copy) -> tuple[str, str]:
    server = project / 'app' / 'remote_llm_server.py'
    job = project / 'scripts' / 'run_remote_model.sbatch'
    if not server.is_file() or not job.is_file():
        raise RuntimeError('The local legacy LLM server or model job script is missing.')
    # Slurm rejects CRLF or a UTF-8 BOM in a batch script's shebang.
    normalized = job.read_text(encoding='utf-8-sig').replace('\r\n', '\n').replace('\r', '\n').encode('utf-8')
    if not normalized.startswith(b'#!/'):
        raise RuntimeError('The local model job script has no Unix shebang.')
    ssh('mkdir -p ~/llmtutor/app ~/llmtutor/scripts')
    with tempfile.TemporaryDirectory(prefix='streamtutor-slurm-') as tmp:
        batch_copy = Path(tmp) / 'run_remote_model.sbatch'
        batch_copy.write_bytes(normalized)
        server_hash, job_hash = _sha256(server), _sha256(batch_copy)
        server_rel = f'app/remote_llm_server_{server_hash[:12]}.py'
        job_rel = f'scripts/run_remote_model_{job_hash[:12]}.sbatch'
        _publish(server, server_rel, server_hash, ssh, copy)
        _publish(batch_copy, job_rel, job_hash, ssh, copy)
    return server_rel, job_rel
