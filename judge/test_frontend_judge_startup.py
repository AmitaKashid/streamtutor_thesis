"""Exercise the actual API startup function without loading speech models."""
import ast
import importlib
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class JudgeStartupTest(unittest.TestCase):
    def test_api_installs_queue_while_the_judge_is_offline(self):
        source=(Path(__file__).resolve().parents[1]/'frontend_api.py').read_text(encoding='utf-8')
        tree=ast.parse(source)
        startup=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='startup_runtime_v1')
        startup.decorator_list=[]
        class FakeEvaluator:
            def is_ready(self): return False
            def __call__(self, _request): return 4,'ok'
        evaluator=FakeEvaluator()
        factory=types.ModuleType('offline_judge_factory')
        factory.make=lambda:evaluator
        installed=[]
        with tempfile.TemporaryDirectory() as tmp:
            env={'os':os,'importlib':importlib,'PROJECT_ROOT':Path(tmp),
                 'DeliveryCoordinator':__import__('judge.runtime_bridge_v1',fromlist=['DeliveryCoordinator']).DeliveryCoordinator,
                 'install_runtime_judge_v1':installed.append}
            module=ast.fix_missing_locations(ast.Module(body=[startup],type_ignores=[]))
            exec(compile(module,'<frontend-api-startup>','exec'),env)
            settings={'LLMTUTOR_JUDGE_V1':'1',
                      'LLMTUTOR_JUDGE_V3_EVALUATOR':'offline_judge_factory:make',
                      'LLMTUTOR_JUDGE_RUBRIC_SHA256':'a'*64,
                      'LLMTUTOR_JUDGE_PROMPT_SHA256':'b'*64}
            with patch.dict(os.environ,settings), patch.dict(sys.modules,{'offline_judge_factory':factory}):
                env['startup_runtime_v1']()
            try:
                self.assertEqual(len(installed),1)
                self.assertTrue(callable(installed[0].service.readiness))
                deadline=time.monotonic()+2
                while time.monotonic()<deadline and installed[0].service.readiness_state=='unknown':
                    time.sleep(.01)
                self.assertEqual(installed[0].service.readiness_state,'waiting')
            finally:
                if installed: installed[0].service.close()


if __name__=='__main__': unittest.main()
