"""Exercise actual streaming pipeline in speech and written delivery modes."""
import time
import threading
import unittest
import contextlib
import io
from test_speech_text_segments import run_pipeline, StreamingTTS


ANSWER = 'A simple tree.\n```mermaid\nflowchart TD\nA["Question"] --> B["Outcome"]\n```\nThe path reaches a leaf.'
CHART = 'A small example.\n```tutor-chart\n{"type":"scatter","title":"Trend","x":"Hours","y":"Score","data":[[1,50],[2,60]]}\n```\nThe points rise.'
TABLE = 'A confusion matrix.\n| Actual / Predicted | Positive | Negative |\n|---|---|---|\n| Positive | TP | FN |\n| Negative | FP | TN |'
TREE = 'An example.\n```tutor-tree\n{"origin":"hypothetical","title":"Toy","features":["Rain"],"target":"Plan","rows":[["Yes","Stay"],["Yes","Stay"],["No","Go"],["No","Go"]]}\n```\nThis is illustrative.'


class DiagramPipelineTests(unittest.TestCase):
    def test_speech_pipeline_suppresses_diagram_across_token_boundaries(self):
        engine = StreamingTTS()
        events = run_pipeline('stream-input', engine, pieces=list(ANSWER), immediate=True)
        spoken = ''.join(''.join(request) for request in engine.requests)
        generated = ''.join(event.get('text','') for event in events if event['type']=='llm_chunk')
        for content in (spoken, generated):
            self.assertNotIn('mermaid', content.lower())
            self.assertNotIn('flowchart', content.lower())
            self.assertNotIn('Question', content)
        self.assertIn('A simple tree.', generated)
        self.assertIn('The path reaches a leaf.', generated)

    def test_written_pipeline_retains_diagram_for_the_renderer(self):
        for output in (ANSWER, CHART, TABLE):
            events = run_pipeline('stream-input', None, enabled=False, pieces=list(output))
            answer = next(event['text'] for event in events if event['type']=='text_complete')
            self.assertEqual(answer, output)

    def test_all_configured_model_routes_share_written_policy_and_streaming(self):
        # Protocol stubs exercise the shared pipeline, not the live models.
        from prompts.registry import compose_prompt
        class LegacyProvider:
            def __init__(self): self.prompts = []
            def stream_with_cancel_metrics(self, prompt, event, **kwargs):
                self.prompts.append(prompt)
                yield from [TREE[:20], TREE[20:]]
        class ThinkingProvider:
            def __init__(self): self.prompts = []
            def stream_with_cancel(self, prompt, event, **kwargs):
                self.prompts.append(prompt)
                yield from [TREE[:20], TREE[20:]]
        models = ('llama3_8b_q4', 'gemma4_26b_q3', 'qwen3_5_9b_q6',
                  'gemma4_e4b_thinking', 'bonsai2_9b_thinking')
        for model in models:
            for style in ('socratic', 'inquiry', 'adaptive', 'collaborative'):
                with self.subTest(model=model, style=style), contextlib.redirect_stdout(io.StringIO()):
                    provider = LegacyProvider() if model.startswith('llama') else ThinkingProvider()
                    events = run_pipeline('stream-input', None, enabled=False, llm=provider,
                        transcript='What is a decision tree?', composer=compose_prompt,
                        args_overrides={'llm_model':model, 'teaching_style':style})
                    self.assertEqual(len(provider.prompts), 1)
                    self.assertIn('```tutor-tree', provider.prompts[0])
                    answer = next(event['text'] for event in events if event['type']=='text_complete')
                    self.assertIn('```tutor-tree', answer)
                    self.assertIn('first split uses `Rain`', answer)
                    if style == 'socratic':
                        self.assertNotIn('This is illustrative.', answer)
                    else:
                        self.assertIn('This is illustrative.', answer)

    def test_confusion_matrix_drops_unrelated_tree_and_unanswerable_followup(self):
        import json
        data = {'origin':'hypothetical','title':'Flu Detection','features':['Symptoms'],'target':'Class',
                'rows':[['Cough,Fever','Flu']]*4 + [['SoreThroat','NoFlu']]*12}
        matrix = ('| True Membership \\ Predicted | Predicted Positive | Predicted Negative |\n'
                  '|---|---|---|\n| Actual Positive | TP: 4 | FN: 0 |\n'
                  '| Actual Negative | FP: 4 | TN: 8 |\n')
        output = 'A binary confusion matrix.\n```tutor-tree\n' + json.dumps(data) + '\n```\n' + matrix + '\nImprove recall beyond 100%.'
        with contextlib.redirect_stdout(io.StringIO()):
            events = run_pipeline('stream-input', None, enabled=False, pieces=list(output),
                transcript='What is a confusion matrix?', args_overrides={'teaching_style':'socratic'})
        answer = next(event['text'] for event in events if event['type']=='text_complete')
        self.assertNotIn('tutor-tree', answer)
        self.assertIn('FP: 4', answer)
        self.assertIn('actual negative case is predicted positive', answer)
        self.assertNotIn('Improve recall beyond 100%', answer)

    def test_judge_gets_text_projection_with_computed_tree_paths(self):
        candidates = []
        with contextlib.redirect_stdout(io.StringIO()):
            events = run_pipeline('stream-input', None, enabled=False, pieces=list(TREE),
                transcript='Explain with an example', args_overrides={'teaching_style':'socratic'},
                evaluation_sink=lambda candidate, status: candidates.append((candidate, status)))
        self.assertEqual(len(candidates), 1)
        candidate, status = candidates[0]
        shown = next(event['text'] for event in events if event['type']=='text_complete')
        self.assertEqual(status, 'completed')
        self.assertIn('```tutor-tree', shown)
        self.assertIn('Rain = Yes -> predict Stay', candidate.answer)
        self.assertIn('Rain = No -> predict Go', candidate.answer)
        self.assertNotIn('```tutor-tree', candidate.answer)
        self.assertEqual(candidate.answer_representation, 'rendered_text_projection')

    def test_matrix_intro_streams_before_the_table_or_model_completion(self):
        release, first_text = threading.Event(), threading.Event()
        class PausedProvider:
            def stream(self, _prompt):
                yield 'A confusion matrix compares predictions with actual classes.'
                if not release.wait(5): raise TimeoutError('test did not release')
                yield '\n' + TABLE
        def capture(event, _playback):
            if event.get('type') == 'llm_chunk' and event.get('text'):
                first_text.set()
        outcomes = []
        def run():
            try:
                outcomes.append(run_pipeline('stream-input', None, enabled=False, llm=PausedProvider(),
                    transcript='What is a confusion matrix?', args_overrides={'teaching_style':'socratic'}, callback=capture))
            except Exception as exc:
                outcomes.append(exc)
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            self.assertTrue(first_text.wait(3))
            self.assertTrue(worker.is_alive())
        finally:
            release.set()
            worker.join(6)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(outcomes), 1)
        if isinstance(outcomes[0], Exception): raise outcomes[0]

    def test_speech_pipeline_suppresses_chart_across_token_boundaries(self):
        engine = StreamingTTS()
        events = run_pipeline('stream-input', engine, pieces=list(CHART), immediate=True)
        spoken = ''.join(''.join(request) for request in engine.requests)
        generated = ''.join(event.get('text','') for event in events if event['type']=='llm_chunk')
        for content in (spoken, generated):
            self.assertNotIn('tutor-chart', content.lower())
            self.assertNotIn('"scatter"', content.lower())
        self.assertIn('A small example.', generated)
        self.assertIn('The points rise.', generated)

    def test_speech_pipeline_suppresses_data_tree_for_every_token_boundary(self):
        engine = StreamingTTS()
        events = run_pipeline('stream-input', engine, pieces=list(TREE), immediate=True)
        spoken = ''.join(''.join(request) for request in engine.requests)
        generated = ''.join(event.get('text', '') for event in events if event['type'] == 'llm_chunk')
        for content in (spoken, generated):
            self.assertNotIn('tutor-tree', content)
            self.assertNotIn('"origin"', content)
        self.assertIn('This is illustrative.', generated)

    def test_written_first_text_is_delivered_before_diagram_is_generated(self):
        release = threading.Event()
        first_text = threading.Event()
        calls = []
        outcomes = []
        class PausedProvider:
            def stream(self, _prompt):
                calls.append(1)
                yield 'A simple tree.'
                if not release.wait(5):
                    raise TimeoutError('test did not release the stream')
                yield ANSWER[len('A simple tree.'):]
        def capture(event, _playback):
            if event.get('type') == 'llm_chunk' and event.get('text'):
                first_text.set()
        def run():
            try:
                outcomes.append(run_pipeline('stream-input', None, enabled=False,
                                             llm=PausedProvider(), callback=capture))
            except Exception as exc:
                outcomes.append(exc)
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            self.assertTrue(first_text.wait(3), 'first text was blocked by the unfinished diagram')
            self.assertTrue(worker.is_alive(), 'the provider was expected to remain paused')
            self.assertEqual(len(calls), 1)
        finally:
            release.set()
            worker.join(6)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(outcomes), 1)
        if isinstance(outcomes[0], Exception):
            raise outcomes[0]
        complete = next(event['text'] for event in outcomes[0] if event['type'] == 'text_complete')
        self.assertEqual(complete, ANSWER)
        self.assertEqual(len(calls), 1)

    def test_timing_provider_also_suppresses_diagram(self):
        class TimedProvider:
            def stream_with_timing(self, _prompt):
                now = time.perf_counter()
                for piece in list(ANSWER):
                    yield piece, {'request_start_s':now, 'first_token_s':now}
        engine = StreamingTTS()
        events = run_pipeline('stream-input', engine, llm=TimedProvider(), immediate=True)
        text = ''.join(event.get('text','') for event in events if event['type']=='llm_chunk')
        self.assertNotIn('flowchart', text.lower())
        self.assertIn('The path reaches a leaf.', text)


if __name__ == '__main__': unittest.main()
