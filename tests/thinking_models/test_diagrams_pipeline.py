"""Exercise actual streaming pipeline in speech and written delivery modes."""
import time
import threading
import unittest
from test_speech_text_segments import run_pipeline, StreamingTTS


ANSWER = 'A simple tree.\n```mermaid\nflowchart TD\nA["Question"] --> B["Outcome"]\n```\nThe path reaches a leaf.'
CHART = 'A small example.\n```tutor-chart\n{"type":"scatter","title":"Trend","x":"Hours","y":"Score","data":[[1,50],[2,60]]}\n```\nThe points rise.'
TABLE = 'A confusion matrix.\n| Actual / Predicted | Positive | Negative |\n|---|---|---|\n| Positive | TP | FN |\n| Negative | FP | TN |'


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
