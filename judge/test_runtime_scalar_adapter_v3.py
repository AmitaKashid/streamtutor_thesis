"""Adapter tests with stubbed external provider: no GPU or remote endpoint required."""
import importlib
import hashlib
import inspect
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from judge.runtime_service_v1 import ReferenceUnavailable
from judge.runtime_contract_v1 import EvaluationRequest, TurnOutcome, CONTRACT_VERSION


class StubJudge:
    def __init__(self): self.calls=[]
    def evaluate_dimension(self, **kwargs):
        self.calls.append(kwargs)
        return {"status":"valid", "result":{"score":4,"feedback":"Evidence supports the response"}}


def frozen_prompt_stub():
    return 'frozen'


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.original = sys.modules.pop('judge.runtime_scalar_adapter_v3',None)
        fake_scalar = types.ModuleType('judge.scalar_evaluator_v3')
        fake_scalar.ScalarJudgeV3 = object
        fake_scalar.load_frozen_rubric = lambda x: None
        fake_remote = types.ModuleType('llm.llmcli.providers.remote_http')
        fake_remote.RemoteHTTPProvider = object
        with patch.dict(sys.modules, {'judge.scalar_evaluator_v3':fake_scalar,
                                      'llm':types.ModuleType('llm'),
                                      'llm.llmcli':types.ModuleType('llm.llmcli'),
                                      'llm.llmcli.providers':types.ModuleType('llm.llmcli.providers'),
                                      'llm.llmcli.providers.remote_http':fake_remote}):
            self.module=importlib.import_module('judge.runtime_scalar_adapter_v3')
    def tearDown(self):
        sys.modules.pop('judge.runtime_scalar_adapter_v3',None)
        if self.original is not None: sys.modules['judge.runtime_scalar_adapter_v3']=self.original

    def request(self):
        return EvaluationRequest(
            contract_version=CONTRACT_VERSION,turn_id='t',conversation_id='c',
            outcome=TurnOutcome.DELIVERED,question_text='What is entropy?',
            generated_answer_text='Entropy measures uncertainty.',
            delivered_answer_text='Entropy measures uncertainty.',
            history=(),evidence=(),tutor_model_id='qwen',
            tutor_prompt_sha256='a'*64,rubric_sha256='b'*64,
            judge_model_id='fare_20b_q4',judge_prompt_sha256='c'*64,
            evaluation_dimension='correctness',teacher_style='socratic',
            generation_completed=True,delivery_completed=True)

    def test_missing_gold_skips_without_judge_call(self):
        m=StubJudge(); adapter=self.module.RuntimeScalarV3Adapter(m,{})
        with self.assertRaises(ReferenceUnavailable): adapter(self.request())
        self.assertEqual([],m.calls)

    def test_real_reference_passed_to_v3_evaluator(self):
        m=StubJudge(); adapter=self.module.RuntimeScalarV3Adapter(m,{
            'What is entropy?':'Entropy is a measure of uncertainty.'})
        self.assertEqual((4,'Evidence supports the response'),adapter(self.request()))
        self.assertEqual(m.calls[0]['reference_answer'],'Entropy is a measure of uncertainty.')
        self.assertEqual(m.calls[0]['dimension'],'correctness')

    def test_deferred_factory_validates_artifacts_without_requiring_judge_health(self):
        provider=types.SimpleNamespace(healthcheck=Mock(return_value=False))
        fake_scalar=types.ModuleType('judge.scalar_evaluator_v3')
        fake_scalar.build_scalar_prompt_v3=frozen_prompt_stub
        digest=hashlib.sha256(inspect.getsource(frozen_prompt_stub).encode('utf-8')).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            registry=Path(tmp)/'references.json'
            registry.write_text(json.dumps({'Question?':'Reference'}),encoding='utf-8')
            env={'LLMTUTOR_RUBRIC_V3_PATH':'rubric.json',
                 'LLMTUTOR_REFERENCE_REGISTRY_JSON':str(registry),
                 'LLMTUTOR_JUDGE_URL':'http://127.0.0.1:8004',
                 'LLMTUTOR_JUDGE_RUBRIC_SHA256':'a'*64,
                 'LLMTUTOR_JUDGE_PROMPT_SHA256':digest}
            with patch.dict(os.environ,env), patch.dict(sys.modules,{'judge.scalar_evaluator_v3':fake_scalar}), \
                 patch.object(self.module,'load_frozen_rubric',return_value=types.SimpleNamespace(sha256='a'*64)), \
                 patch.object(self.module,'RemoteHTTPProvider',return_value=provider), \
                 patch.object(self.module,'ScalarJudgeV3',side_effect=lambda llm,**kw:types.SimpleNamespace(llm=llm)):
                with self.assertRaisesRegex(RuntimeError,'failed health check'):
                    self.module.make_runtime_scalar_v3_adapter()
                provider.healthcheck.reset_mock()
                adapter=self.module.make_deferred_runtime_scalar_v3_adapter()
                provider.healthcheck.assert_not_called()
                self.assertFalse(adapter.is_ready())
                with patch.dict(os.environ,{'LLMTUTOR_JUDGE_RUBRIC_SHA256':'b'*64}):
                    with self.assertRaisesRegex(ValueError,'rubric SHA256'):
                        self.module.make_deferred_runtime_scalar_v3_adapter()

if __name__=='__main__': unittest.main()
