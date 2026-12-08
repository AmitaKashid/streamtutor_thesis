"""Verify versioned cluster uploads without connecting to a real cluster."""
import hashlib
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import remote_llm_deploy as deploy
from scripts import start_all_models as launcher


class FakeCluster:
    def __init__(self):
        self.files = {}
        self.copies = []
        self.corrupt_upload = False
    def copy(self, local, remote):
        self.assert_prefix(remote)
        content = Path(local).read_bytes()
        self.copies.append((remote, content))
        self.files[remote.removeprefix('llmtutor/')] = b'wrong' if self.corrupt_upload else content
    def assert_prefix(self, remote):
        if not remote.startswith('llmtutor/'):
            raise AssertionError(remote)
    def ssh(self, command):
        if command.startswith('mkdir -p '): return ''
        if not command.startswith('cd ~/llmtutor && '): raise AssertionError(command)
        command = command.split(' && ', 1)[1]
        if command.startswith('if test -f '):
            tokens = shlex.split(command)
            path = tokens[3].rstrip(';')
            if path not in self.files: return ''
            return f"{hashlib.sha256(self.files[path]).hexdigest()}  {path}"
        tokens = shlex.split(command)
        if tokens[:2] == ['mv','-n']:
            source, dest = tokens[2:4]
            if dest not in self.files:
                self.files[dest] = self.files.pop(source)
            return ''
        if tokens[:2] == ['rm','-f']:
            if '.upload-' not in tokens[2]: raise AssertionError('unexpected deletion')
            self.files.pop(tokens[2], None)
            return ''
        raise AssertionError(command)


class DeployTest(unittest.TestCase):
    def project(self, root):
        root = Path(root)
        (root / 'app').mkdir()
        (root / 'scripts').mkdir()
        (root / 'app' / 'remote_llm_server.py').write_bytes(b'print(1)\r\n')
        (root / 'scripts' / 'run_remote_model.sbatch').write_bytes(b'\xef\xbb\xbf#!/bin/bash\r\necho ok\r\n')
        return root

    def test_publishes_verified_versions_and_reuses_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.project(tmp)
            cluster = FakeCluster()
            paths = deploy.prepare_remote_scripts(root, cluster.ssh, cluster.copy)
            self.assertEqual(len(cluster.copies), 2)
            self.assertTrue(paths[0].startswith('app/remote_llm_server_'))
            self.assertTrue(paths[1].startswith('scripts/run_remote_model_'))
            self.assertTrue(cluster.files[paths[1]].startswith(b'#!/bin/bash\n'))
            self.assertNotIn(b'\r', cluster.files[paths[1]])
            self.assertEqual(deploy.prepare_remote_scripts(root, cluster.ssh, cluster.copy), paths)
            self.assertEqual(len(cluster.copies), 2)
            self.assertFalse(any('.upload-' in name for name in cluster.files))

    def test_refuses_to_replace_an_existing_different_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.project(tmp)
            cluster = FakeCluster()
            server_hash = deploy._sha256(root / 'app' / 'remote_llm_server.py')
            path = f'app/remote_llm_server_{server_hash[:12]}.py'
            cluster.files[path] = b'user content'
            with self.assertRaisesRegex(RuntimeError, 'was not changed'):
                deploy.prepare_remote_scripts(root, cluster.ssh, cluster.copy)
            self.assertEqual(cluster.files[path], b'user content')
            self.assertEqual(cluster.copies, [])

    def test_checksum_failure_never_publishes_a_bad_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.project(tmp)
            cluster = FakeCluster(); cluster.corrupt_upload = True
            with self.assertRaisesRegex(RuntimeError, 'failed its SHA-256'):
                deploy.prepare_remote_scripts(root, cluster.ssh, cluster.copy)
            self.assertEqual(cluster.files, {})

    def test_launcher_passes_verified_paths_and_existing_cuda_settings(self):
        paths = ('app/remote_llm_server_0123456789ab.py', 'scripts/run_remote_model_0123456789ab.sbatch')
        with patch.object(deploy, 'prepare_remote_scripts', return_value=paths), \
             patch.object(launcher.subprocess, 'run') as run, \
             patch.dict('os.environ', {'AUDIOCPP_QWEN3_BASE_URL':'http://127.0.0.1:8098'}):
            launcher.start_legacy_stack(Path('legacy.ps1'))
        env = run.call_args.kwargs['env']
        self.assertEqual(env['STREAMTUTOR_REMOTE_SERVER'], paths[0])
        self.assertEqual(env['STREAMTUTOR_REMOTE_JOB'], paths[1])
        self.assertEqual(env['AUDIOCPP_QWEN3_BASE_URL'], 'http://127.0.0.1:8098')
        self.assertEqual(run.call_args.args[0][-1], 'legacy.ps1')


if __name__ == '__main__': unittest.main()
