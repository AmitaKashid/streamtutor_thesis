"""Task 5 must validate its frozen protocol before serving without FARE."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import task5_acceptance


class OfflineStartTest(unittest.TestCase):
    def test_api_starts_with_verified_artifacts_while_judge_is_offline(self):
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / 'references.json'
            try:
                with patch.object(task5_acceptance, 'REGISTRY', registry), \
                     patch.dict(os.environ, {}, clear=False), \
                     patch('llm.llmcli.providers.remote_http.RemoteHTTPProvider.healthcheck', return_value=False) as health, \
                     patch('uvicorn.run') as run:
                    task5_acceptance.serve()
                    health.assert_not_called()
                    self.assertTrue(registry.is_file())
                    self.assertTrue(os.environ['LLMTUTOR_JUDGE_V3_EVALUATOR'].endswith(
                        ':make_deferred_runtime_scalar_v3_adapter'))
                    self.assertEqual(run.call_args.args[0], 'frontend_api:app')
            finally:
                os.chdir(old_cwd)


if __name__ == '__main__':
    unittest.main()
