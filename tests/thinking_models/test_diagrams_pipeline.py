"""Exercise actual streaming pipeline in speech and written delivery modes."""
import time
import unittest
from test_speech_text_segments import run_pipeline, StreamingTTS


ANSWER = 'A simple tree.\n```mermaid\nflowchart TD\nA["Question"] --> B["Outcome"]\n```\nThe path reaches a leaf.'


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
        events = run_pipeline('stream-input', None, enabled=False, pieces=list(ANSWER))
        answer = next(event['text'] for event in events if event['type']=='text_complete')
        self.assertEqual(answer, ANSWER)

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
