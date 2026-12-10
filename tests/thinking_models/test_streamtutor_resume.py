import importlib.util
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import sys

PATH = Path(__file__).resolve().parents[2] / "scripts" / "start_streamtutor_resume.py"
spec = importlib.util.spec_from_file_location("resume", PATH)
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)


class OneCycle(BaseException):
    pass


class ResumeTests(unittest.TestCase):
    def setUp(self):
        resume.LOGGED.clear()
        resume.DEPLOYED_SCRIPTS = None

    def test_job_status_extracts_actual_slurm_reason(self):
        cluster = SimpleNamespace(ssh=mock.Mock(return_value="556678|PENDING|(null)|Resources"))
        self.assertEqual(resume.read_job(cluster, "556678"), ["PENDING", "(null)", "Resources"])
        self.assertIn("squeue -h -j 556678", cluster.ssh.call_args.args[0])

    def test_job_status_rejects_bad_job_id_and_output(self):
        cluster = SimpleNamespace(ssh=mock.Mock(return_value="unexpected"))
        with self.assertRaises(RuntimeError):
            resume.read_job(cluster, "1;scancel")
        cluster.ssh.assert_not_called()
        with self.assertRaises(RuntimeError):
            resume.read_job(cluster, "556678")

    def test_remote_server_requires_matching_markers_and_health(self):
        cluster = SimpleNamespace(ssh=mock.Mock(side_effect=[
            "556677\ngpu08\n8002", json.dumps({"status": "ok"})]))
        self.assertTrue(resume.verify_remote_server(cluster, "gemma4_26b_q3", 8002, "556677", "gpu08"))
        self.assertEqual(cluster.ssh.call_count, 2)
        cluster.ssh = mock.Mock(return_value="123\ngpu08\n8002")
        self.assertFalse(resume.verify_remote_server(cluster, "gemma4_26b_q3", 8002, "556677", "gpu08"))
        self.assertEqual(cluster.ssh.call_count, 1)
        cluster.ssh.reset_mock()
        self.assertFalse(resume.verify_remote_server(cluster, "gemma4_26b_q3", 8002, "556677", "gpu08;bad"))
        cluster.ssh.assert_not_called()

    def test_pending_llama_reports_reason_without_blocking_or_starting_tunnel(self):
        cluster = SimpleNamespace(jobs=mock.Mock(return_value=[("556678", "PENDING", "(null)")]))
        out = io.StringIO()
        with mock.patch.object(resume, "read_job", return_value=["PENDING", "(null)", "Resources"]), \
             mock.patch.object(resume.subprocess, "Popen") as popen, \
             mock.patch.object(resume.time, "sleep", side_effect=OneCycle), \
             mock.patch("sys.stdout", out):
            with self.assertRaises(OneCycle):
                resume.watch_legacy(cluster, resume.LEGACY[1])
        popen.assert_not_called()
        self.assertIn("reason=Resources", out.getvalue())

    def test_existing_job_is_reused_without_submitting(self):
        cluster = SimpleNamespace(jobs=mock.Mock(return_value=[("556678", "PENDING", "(null)")]),
                                  ssh=mock.Mock())
        self.assertEqual(resume.ensure_legacy_job(cluster, resume.LEGACY[1]), "556678")
        cluster.ssh.assert_not_called()

    def test_only_missing_job_is_submitted_with_llama_limits(self):
        cluster = SimpleNamespace(jobs=mock.Mock(side_effect=[[], []]), ssh=mock.Mock(return_value="900001;cluster"))
        resume.DEPLOYED_SCRIPTS = ("app/remote_llm_server_0123456789ab.py",
                                   "scripts/run_remote_model_0123456789ab.sbatch")
        self.assertEqual(resume.ensure_legacy_job(cluster, resume.LEGACY[1]), "900001")
        self.assertEqual(cluster.jobs.call_count, 2)
        command = cluster.ssh.call_args.args[0]
        self.assertIn("sbatch --parsable --job-name=llmtutor_llama --export=ALL", command)
        self.assertIn("--n-ctx 4096 --max-new-tokens 768", command)
        self.assertNotIn("scancel", command)

    def test_judge_submission_preserves_partition(self):
        cluster = SimpleNamespace(jobs=mock.Mock(side_effect=[[], []]), ssh=mock.Mock(return_value="900002"))
        resume.DEPLOYED_SCRIPTS = ("app/remote_llm_server_0123456789ab.py",
                                   "scripts/run_remote_model_0123456789ab.sbatch")
        self.assertEqual(resume.ensure_legacy_job(cluster, resume.LEGACY[3]), "900002")
        self.assertIn("--partition=gpu46GB", cluster.ssh.call_args.args[0])

    def test_running_gemma_opens_its_own_tracked_ssh_tunnel(self):
        cluster = SimpleNamespace(jobs=mock.Mock(return_value=[("556677", "RUNNING", "gpu08")]),
                                  KEY="key", USER="user", LOGIN="login")
        with mock.patch.object(resume, "read_job", return_value=["RUNNING", "gpu08", "gpu08"]), \
             mock.patch.object(resume, "healthy", return_value=False), \
             mock.patch.object(resume, "is_free", return_value=True), \
             mock.patch.object(resume, "verify_remote_server", return_value=True), \
             mock.patch.object(resume.subprocess, "Popen") as popen, \
             mock.patch.object(resume.time, "sleep", side_effect=OneCycle):
            with self.assertRaises(OneCycle):
                resume.watch_legacy(cluster, resume.LEGACY[0])
        command = popen.call_args.args[0]
        self.assertEqual(command[0], "ssh")
        self.assertIn("127.0.0.1:8002:gpu08:8002", command)

    def test_api_starts_without_waiting_for_judge(self):
        with mock.patch.object(resume, "healthy", return_value=False), \
             mock.patch.object(resume, "is_free", return_value=True), \
             mock.patch.object(resume, "new_window") as start, \
             mock.patch.object(resume.time, "sleep", side_effect=OneCycle):
            with self.assertRaises(OneCycle):
                resume.watch_judge_and_start_api({})
        start.assert_called_once()
        self.assertEqual(start.call_args.args[0][-2:], [str(resume.ROOT / "task5_acceptance.py"), "serve"])
        self.assertIn("evaluations queue", resume.LOGGED["api"])

    def test_judge_ready_starts_normal_api_with_tts_environment(self):
        def healthy(port, *args, **kwargs):
            return port == 8004
        env = {"AUDIOCPP_QWEN3_BASE_URL": "http://127.0.0.1:8098"}
        with mock.patch.object(resume, "healthy", side_effect=healthy), \
             mock.patch.object(resume, "is_free", return_value=True), \
             mock.patch.object(resume, "new_window") as start, \
             mock.patch.object(resume.time, "sleep", side_effect=OneCycle):
            with self.assertRaises(OneCycle):
                resume.watch_judge_and_start_api(env)
        self.assertEqual(start.call_args.kwargs["env"], env)
        self.assertEqual(start.call_args.args[0][-2:], [str(resume.ROOT / "task5_acceptance.py"), "serve"])

    def test_api_only_preserves_audio_routes_without_starting_jobs(self):
        env = {"AUDIOCPP_QWEN3_BASE_URL": "http://127.0.0.1:8098"}
        fake_os = SimpleNamespace(name='nt', environ=os.environ, pathsep=os.pathsep)
        previous_path = list(sys.path)
        try:
            with mock.patch.object(resume, 'os', fake_os), \
                 mock.patch.object(sys, 'argv', ['launcher', '--api-only']), \
                 mock.patch.object(Path, 'is_file', return_value=True), \
                 mock.patch.object(resume, 'prepare_audio_routes', return_value=env), \
                 mock.patch.object(resume, 'healthy', return_value=False), \
                 mock.patch.object(resume, 'is_free', return_value=True), \
                 mock.patch.object(resume.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run, \
                 mock.patch.object(resume, 'new_window') as window:
                resume.main()
        finally:
            sys.path[:] = previous_path
        window.assert_not_called()
        self.assertEqual(run.call_args.kwargs['env'], env)
        self.assertEqual(run.call_args.args[0][-2:], [str(resume.ROOT / 'task5_acceptance.py'), 'serve'])

    def test_unhealthy_occupied_port_is_not_stopped_or_replaced(self):
        with mock.patch.object(resume, "healthy", return_value=False), \
             mock.patch.object(resume, "is_free", return_value=False), \
             mock.patch.object(resume, "new_window") as start:
            resume.start_local("test", 8097, ["example"])
        start.assert_not_called()

    def test_ps_quoting_handles_quotes_and_spaces(self):
        self.assertEqual(resume.ps_quote("C:/user's files/a.py"), "'C:/user''s files/a.py'")

    def test_subprocess_venv_is_explicit(self):
        value = resume.venv_env({"PATH": "old-path"}, Path("/app/stt"))
        self.assertEqual(value["VIRTUAL_ENV"], "/app/stt/.venv")
        self.assertTrue(value["PATH"].startswith("/app/stt/.venv/Scripts" + resume.os.pathsep))
        self.assertTrue(value["PATH"].endswith("old-path"))

    def test_real_local_http_health(self):
        class Health(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
            def log_message(self, format, *args):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Health)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            self.assertTrue(resume.healthy(server.server_port))
            self.assertFalse(resume.healthy(server.server_port, field="engine", expected="mega-asr"))
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

    def test_audio_fallback_clears_stale_per_model_routes(self):
        with mock.patch.object(resume, "load_fast_helper", side_effect=RuntimeError("not available")), \
             mock.patch.dict(resume.os.environ, {"AUDIOCPP_QWEN3_BASE_URL": "http://127.0.0.1:9999"}):
            env = resume.prepare_audio_routes()
        self.assertNotIn("AUDIOCPP_QWEN3_BASE_URL", env)
        self.assertEqual(env["AUDIOCPP_BASE_URL"], "http://127.0.0.1:8097")

    def test_managed_breeze_defers_optional_transcription_services(self):
        with mock.patch.object(resume, 'start_local') as start, \
             mock.patch.object(resume, 'is_free', return_value=False), \
             mock.patch.object(resume, 'new_window'):
            resume.start_local_services({'STREAMTUTOR_MANAGED_BREEZE': '1'})
        self.assertEqual([call.args[1] for call in start.call_args_list], [8097])

    def test_without_managed_breeze_existing_stt_startup_is_preserved(self):
        with mock.patch.object(resume, 'start_local') as start, \
             mock.patch.object(resume, 'is_free', return_value=False), \
             mock.patch.object(resume, 'new_window'):
            resume.start_local_services({})
        self.assertEqual([call.args[1] for call in start.call_args_list], [8097, 8095, 8096])


if __name__ == "__main__":
    unittest.main()
