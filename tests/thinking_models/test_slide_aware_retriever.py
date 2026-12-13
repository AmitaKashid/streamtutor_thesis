import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from rag.rag_retrieve import RagRetriever


class FakeEmbedder:
    def __init__(self):
        self.queries = []

    def encode(self, texts, **kwargs):
        self.queries.extend(texts)
        q = np.zeros((1, 384), dtype=np.float32)
        q[0, 0] = 1
        return q


class SlideAwareRetrieverTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        self.pdfs = self.path / 'pdfs'
        self.pdfs.mkdir()
        self.pdf = self.pdfs / 'course.pdf'
        self.pdf.write_bytes(b'original course PDF')
        self.records = [
            {'slide_id':'s1', 'lecture_id':'course', 'pdf_page':1, 'source_pdf':'course.pdf',
             'title':'Trees', 'index_text':'decision tree', 'context_text':'Tree context', 'reviewed_note':''},
            {'slide_id':'s2', 'lecture_id':'course', 'pdf_page':2, 'source_pdf':'course.pdf',
             'title':'Bayes', 'index_text':'bayes theorem probability', 'context_text':'Bayes context',
             'reviewed_note':'An inspected example.'},
        ]
        self.corpus = self.path/'corpus.jsonl'
        self.corpus.write_text(''.join(json.dumps(x)+'\n' for x in self.records), encoding='utf-8')
        self.slides = self.path/'slides.jsonl'
        self.slides.write_text(''.join(json.dumps({'slide_id':x['slide_id'],'text_for_embedding':x['context_text']})+'\n' for x in self.records),encoding='utf-8')
        self.index = self.path/'index.npz'
        vectors = np.zeros((2,384),dtype=np.float32); vectors[0,0]=1; vectors[1,1]=1
        np.savez_compressed(self.index, vecs=vectors, ids=np.asarray(['s1','s2']))
        digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        self.manifest=self.path/'manifest.json'
        self.manifest.write_text(json.dumps({'schema':'slide-aware-rag-v1','embedding_model':'model',
            'embedding_revision':'test-revision','query_prefix':'query: ', 'records':2,
            'documents':{'course.pdf':digest(self.pdf)},
            'corpus_sha256_normalized_newlines':hashlib.sha256(
                self.corpus.read_text(encoding='utf-8').encode('utf-8')).hexdigest(),
            'index_sha256':digest(self.index)}),encoding='utf-8')
        self.config=self.path/'retrieval.yaml'
        self.config.write_text(yaml.safe_dump({'retrieval_mode':'hybrid','embedding_model':'model',
            'device':'cpu',
            'kb_slides_path':str(self.slides),'pdf_dir':str(self.pdfs),'manifest_path':str(self.manifest),
            'slide_aware_corpus_path':str(self.corpus),'slide_aware_index_path':str(self.index)}),encoding='utf-8')
        self.fake=FakeEmbedder()
        patcher=patch('rag.rag_retrieve.SentenceTransformer',return_value=self.fake)
        self.model=patcher.start(); self.addCleanup(patcher.stop)

    def test_pinned_model_hybrid_ranking_source_and_reviewed_note(self):
        retriever=RagRetriever(str(self.config))
        self.model.assert_called_once_with('model',device='cpu',revision='test-revision')
        hits=retriever.retrieve('bayes theorem',2)
        self.assertEqual(self.fake.queries,['query: bayes theorem'])
        self.assertEqual({hit.slide_id for hit in hits},{'s1','s2'})
        self.assertTrue(all(hit.score_kind=='rrf' for hit in hits))
        context = retriever.format_context(hits)
        self.assertIn('An inspected example.', context)
        self.assertIn('Do not infer missing table relationships', context)
        self.assertEqual(retriever.retrieve('  '),[])
        with self.assertRaises(ValueError): retriever.retrieve('bayes',0)

    def test_reviewed_annotations_are_bound_to_source_and_checksum(self):
        note_file = self.path / 'notes.json'
        note = {'slide_id':'s2', 'source_pdf':'course.pdf', 'pdf_page':2,
                'pdf_sha256':hashlib.sha256(self.pdf.read_bytes()).hexdigest(),
                'text':'[Reviewed formula] P(H|E) = P(E|H)P(H) / P(E)'}
        note_file.write_text(json.dumps({'schema':'reviewed-slide-annotations-v1',
                                         'annotations':[note]}), encoding='utf-8')
        cfg = yaml.safe_load(self.config.read_text(encoding='utf-8'))
        cfg['reviewed_annotations_path'] = str(note_file)
        cfg['reviewed_annotations_sha256'] = hashlib.sha256(note_file.read_text(encoding='utf-8').encode()).hexdigest()
        self.config.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        retriever = RagRetriever(str(self.config))
        self.assertIn('[Reviewed formula]', retriever.format_context(retriever.retrieve('bayes theorem', 2)))
        note_file.write_text(note_file.read_text(encoding='utf-8') + ' ', encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'annotations checksum mismatch'):
            RagRetriever(str(self.config))

    def test_changed_pdf_is_rejected_before_model_load(self):
        self.pdf.write_bytes(b'different PDF')
        with self.assertRaisesRegex(RuntimeError,'source PDF changed'):
            RagRetriever(str(self.config))
        self.model.assert_not_called()

    def test_windows_line_endings_do_not_change_corpus_hash(self):
        normalized = self.corpus.read_text(encoding='utf-8')
        self.corpus.write_bytes(normalized.replace('\n', '\r\n').encode('utf-8'))
        retriever = RagRetriever(str(self.config))
        self.assertEqual(len(retriever.rows), 2)

    def test_corrupted_index_and_corpus_are_rejected(self):
        self.index.write_bytes(b'corrupted')
        with self.assertRaisesRegex(RuntimeError,'index checksum mismatch'):
            RagRetriever(str(self.config))
        self.corpus.write_text('{}\n',encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError,'corpus checksum mismatch'):
            RagRetriever(str(self.config))
        self.model.assert_not_called()


if __name__ == '__main__': unittest.main()
