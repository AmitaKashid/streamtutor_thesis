"""Preserve the existing follow-up retriever and its visible-history boundary."""
import threading
import time
import types
import unittest
from unittest.mock import Mock

from test_context_measurements import load_memory_class
from test_pipeline_failure import load_pipeline
from prompts.registry import compose_prompt


class FollowupVisibilityTests(unittest.TestCase):
    def run_turn(self, memory, *, transcript='Explain with example', interruption=None, source_hits=None, source_context='', support_status=None):
        queries, prompts, events = [], [], []

        class Retriever:
            def retrieve(self, query, top_k):
                queries.append((query, top_k))
                if support_status:
                    from rag.rag_retrieve import RagHits
                    return RagHits(source_hits or [], support_status=support_status)
                return list(source_hits or [])
            def format_context(self, hits):
                return source_context

        class Provider:
            def stream(self, prompt):
                prompts.append(prompt)
                return iter(['A concise example.'])

        args = types.SimpleNamespace(min_words=1, tts_enabled=False, mode='stream',
            teaching_style='socratic', chunk_first=80, chunk_mid=100, chunk_later=200,
            chunk_wait=1, browser_audio=True, voice_prompt=None, rag_top_k=2,
            rag_print_context=False, llm_model='qwen', thinking_enabled=False,
            conversation_context=True)
        playback = Mock(); playback.interrupted = threading.Event()
        active = threading.Event(); active.set()
        timer = types.SimpleNamespace(elapsed=lambda: 1.0, t0=time.perf_counter())
        run = load_pipeline()
        run.__globals__['compose_prompt'] = compose_prompt
        run.__globals__['build_interrupt_user_query'] = lambda **kwargs: kwargs['interruption_text']
        run(transcript=transcript, stt_time=0, total_timer=timer, llm=Provider(),
            tts_engine=None, retriever=Retriever(), args=args, playback=playback,
            pipeline_active=active, judge=None, conversation_memory=memory,
            interruption_text=interruption, event_cb=events.append)
        return queries[0][0], prompts[0], events

    def test_low_support_status_reaches_prompt_and_frontend_without_blocking_answer(self):
        _, prompt, events = self.run_turn(load_memory_class()(), transcript='How to bake a cake?',
                                         support_status='low_support')
        self.assertIn('No clear match was found in the course slides', prompt)
        self.assertIn({'type': 'sources', 'status': 'low_support', 'data': []}, events)
        self.assertTrue(any(event.get('type') == 'text_complete' for event in events))

    def test_followup_uses_existing_retriever_with_visible_user_topic(self):
        memory = load_memory_class()()
        memory.add_turn('What is a decision tree?', 'An answer.')
        query, prompt, events = self.run_turn(memory)
        self.assertIn('What is a decision tree?', query)
        self.assertIn('Explain with example', query)
        self.assertIn('What is a decision tree?', prompt)
        self.assertIn({'type': 'sources', 'data': []}, events)
        self.assertTrue(any(event.get('type') == 'metrics' and event.get('data', {}).get('ragFollowupAnchored') is True for event in events))

    def test_history_cutoff_does_not_add_a_hidden_user_question(self):
        memory = load_memory_class()(max_chars=20)
        memory.add_turn('What is a decision tree?', 'A very long answer that exceeds the history character limit.')
        query, prompt, events = self.run_turn(memory)
        self.assertEqual(query, 'Explain with example')
        self.assertNotIn('What is a decision tree?', prompt)
        self.assertTrue(any(event.get('type') == 'metrics' and event.get('data', {}).get('ragFollowupAnchored') is False for event in events))

    def test_interruption_does_not_inherit_an_unrelated_older_topic(self):
        memory = load_memory_class()()
        memory.add_turn('What is a decision tree?', 'An answer.')
        query, _, events = self.run_turn(memory, interruption='Explain that')
        self.assertEqual(query, 'Explain that')
        self.assertTrue(any(event.get('type') == 'metrics' and event.get('data', {}).get('ragFollowupAnchored') is False for event in events))

    def test_sources_distinguish_retrieved_from_context_sent(self):
        hits = [types.SimpleNamespace(slide_id='s1', source_pdf='slides.pdf', slide_number=2,
                    title='A slide', text='A passage', score=.2, score_kind='rrf', overlay_pages=(1,)),
                types.SimpleNamespace(slide_id='s2', source_pdf='slides.pdf', slide_number=3,
                    title='Another slide', text='A passage', score=.1, score_kind='rrf', overlay_pages=())]
        _, _, events = self.run_turn(load_memory_class()(), source_hits=hits,
                                     source_context='[s1 | slides.pdf | PDF page 2]\nA passage')
        sources = next(event['data'] for event in events if event.get('type') == 'sources')
        self.assertEqual(len(sources), 2)
        self.assertEqual((sources[0]['pdf_page'], sources[0]['overlay_pages'], sources[0]['score_kind']),
                         (2, [1], 'rrf'))
        self.assertTrue(sources[0]['used_in_context'])
        self.assertFalse(sources[1]['used_in_context'])

    def test_only_visible_student_source_request_selects_source_guidance(self):
        memory = load_memory_class()()
        memory.add_turn('What is a decision tree?', 'On slide six, I2 is f.')
        _, prompt, _ = self.run_turn(memory)
        self.assertIn('self-contained hypothetical example', prompt)
        self.assertNotIn('The student referred to source material', prompt)

        memory = load_memory_class()()
        memory.add_turn('Explain decision trees from the slides', 'An answer.')
        _, prompt, _ = self.run_turn(memory)
        self.assertIn('The student referred to source material', prompt)

        hidden = load_memory_class()(max_chars=20)
        hidden.add_turn('Explain the slides', 'A long answer that exceeds the limit.')
        _, prompt, _ = self.run_turn(hidden)
        self.assertIn('self-contained hypothetical example', prompt)


if __name__ == '__main__':
    unittest.main()
