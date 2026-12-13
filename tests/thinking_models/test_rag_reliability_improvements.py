"""Behavioral checks for evidence packing and cautious retrieval."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from rag.context_packer import pack_context
from rag.hybrid_retrieval import BM25
from rag.rag_retrieve import RagHit, RagHits, RagRetriever
from prompts.registry import compose_prompt


def hit(n, text='raw information ' * 200, **extra):
    return RagHit(score=.18, slide_id=f's{n}', lecture_id='x', slide_number=n,
                  title=f'Title {n}', source_pdf='course.pdf', text=text, **extra)


class EvidencePackingTests(unittest.TestCase):
    def test_complete_reviewed_note_is_prioritized_and_other_headers_remain(self):
        notes = ('[Verified formula] P(H|E) = P(E|H) P(H) / P(E)',)
        hits = [hit(1, annotations=notes), hit(2), hit(3)]
        result = pack_context(hits, 1000, 'what is probability')
        self.assertIn(notes[0], result)
        self.assertIn('[s1 | ', result)
        self.assertIn('[s2 | ', result)
        self.assertIn('[s3 | ', result)
        self.assertLessEqual(len(result), 1000)
        self.assertIn('truncated', result)

    def test_verified_table_gets_space_when_it_is_requested(self):
        hits = [hit(1), hit(2), hit(3)]
        with patch('rag.context_packer.reviewed_table_note', return_value='[Reviewed PDF table transcription: complete rows]'):
            context = pack_context(hits, 1500, 'Explain the patient table')
        self.assertIn('[Reviewed PDF table transcription: complete rows]', context)
        self.assertIn('[s3 | ', context)
        self.assertLessEqual(len(context), 1500)

    def test_does_not_spend_general_question_budget_on_long_table(self):
        with patch('rag.context_packer.reviewed_table_note', return_value='[Reviewed PDF table transcription: rows]'):
            context = pack_context([hit(1)], 800, 'What is a decision tree?')
        self.assertNotIn('[Reviewed PDF table transcription:', context)


class TinyEmbedder:
    def encode(self, texts, **_):
        rows = []
        for text in texts:
            lower = text.lower()
            if 'decision tree' in lower: rows.append([1., 0., 0.])
            elif 'naive bayes' in lower: rows.append([0., 1., 0.])
            else: rows.append([0., 0., 1.])
        return np.asarray(rows, dtype=np.float32)


class RetrievalBehaviorTests(unittest.TestCase):
    def make_retriever(self):
        r = RagRetriever.__new__(RagRetriever)
        r.mode, r.top_k, r.max_context_chars = 'hybrid', 3, 1200
        r.vecs = np.asarray([[1.,0.,0.],[0.,1.,0.]], dtype=np.float32)
        r.rows = [dict(slide_id='tree', lecture_id='x', pdf_page=1, title='Tree', source_pdf='x.pdf',
                       index_text='decision tree', context_text='tree evidence'),
                  dict(slide_id='bayes', lecture_id='y', pdf_page=2, title='Bayes', source_pdf='y.pdf',
                       index_text='naive bayes probability', context_text='bayes evidence')]
        r.embedder, r.query_prefix = TinyEmbedder(), ''
        r.lexical = BM25([x['index_text'] for x in r.rows])
        r.rrf_constant, r.rrf_depth, r.support_gate = 10, 20, True
        r.slide_text_map, r.annotations = {}, {}
        return r

    def test_comparison_covers_each_topic_and_preserves_query(self):
        r = self.make_retriever()
        hits = r.retrieve('Compare decision tree and naive bayes', 2)
        self.assertEqual({h.slide_id for h in hits}, {'tree', 'bayes'})
        self.assertTrue(all(h.selection_reason == 'comparison' for h in hits))
        self.assertIn('Compare decision', hits.query)

    def test_promoted_intro_diagram_is_not_duplicated_for_large_top_k(self):
        r = self.make_retriever()
        r.vecs = np.asarray([[1.,0.,0.]] * 4, dtype=np.float32)
        r.rows = [dict(slide_id=f'tree{i}', lecture_id='x', pdf_page=i, title='Tree', source_pdf='x.pdf',
                       index_text='decision tree', context_text='evidence',
                       reviewed_note='Diagram of a tree.' if i == 4 else '') for i in range(1, 5)]
        r.lexical = BM25([x['index_text'] for x in r.rows])
        hits = r.retrieve('What is a decision tree?', 4)
        self.assertEqual(len(hits), 4)
        self.assertEqual(len({h.slide_id for h in hits}), 4)
        self.assertEqual(hits[2].slide_id, 'tree4')
        self.assertEqual(hits[2].selection_reason, 'introductory_example')

    def test_low_support_produces_per_request_status_without_blocking_answer(self):
        r = self.make_retriever()
        first = r.retrieve('How to bake chocolate cake?')
        second = r.retrieve('decision tree')
        self.assertEqual(first.support_status, 'low_support')
        self.assertFalse(first)
        self.assertEqual(second.support_status, 'ready')
        self.assertTrue(second)
        self.assertEqual(first.support_status, 'low_support')
        prompt = compose_prompt(style='socratic', user_query='How to bake chocolate cake?',
                                retrieval_status=first.support_status)
        self.assertIn('No clear match was found', prompt)
        self.assertIn('not checked against the slides', prompt)

    def test_single_term_is_not_rejected_by_narrow_heuristic(self):
        hits = self.make_retriever().retrieve('unfamiliar')
        self.assertEqual(hits.support_status, 'ready')
        self.assertTrue(hits)


if __name__ == '__main__': unittest.main()
