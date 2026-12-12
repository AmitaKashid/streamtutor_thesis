import ast
import copy
import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rag import reviewed_tables
from rag.reviewed_tables import reviewed_table_note

ROOT = Path(__file__).resolve().parents[2]
SLIDE_ID = '1_Classification_Unit_DTs_S006'


def slide_record():
    with (ROOT / 'data/kb/slides_clean.jsonl').open(encoding='utf-8') as source:
        return next(row for line in source if (row := json.loads(line))['slide_id'] == SLIDE_ID)


def format_context_method():
    tree = ast.parse((ROOT / 'rag/rag_retrieve.py').read_text(encoding='utf-8'))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'RagRetriever')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'format_context')
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
                              method], type_ignores=[])
    env = {}
    exec(compile(ast.fix_missing_locations(module), '<retriever>', 'exec'), env)
    return env['format_context']


class ReviewedTablesTests(unittest.TestCase):
    def test_cells_match_flattened_source_and_known_pdf_table(self):
        slide = slide_record()
        table = json.loads((ROOT / 'data/kb/reviewed_tables.json').read_text(encoding='utf-8'))['tables'][SLIDE_ID]
        self.assertEqual(table['pdf_sha256'], hashlib.sha256(
            (ROOT / 'data/pdfs/1_Classification_Unit_DTs.pdf').read_bytes()).hexdigest())
        raw_rows = [line for line in slide['raw_text'].splitlines() if line.startswith('#')]
        self.assertEqual([' '.join(row) for row in table['rows']], raw_rows)
        self.assertEqual(table['columns'][6:], ['I9', 'I26', 'Response'])
        self.assertEqual({row[6] for row in table['rows']}, {'r', 'b', 'l'})
        self.assertEqual(table['rows'][3][-1], 'yes')
        self.assertEqual([(row[0], row[-1]) for row in table['rows'] if row[7] == 'yes'],
                         [('#2', 'no'), ('#7', 'yes'), ('#13', 'yes'), ('#15', 'no')])

    def test_note_is_available_only_for_exact_source(self):
        slide = slide_record()
        text = slide['text_for_embedding']
        note = reviewed_table_note(SLIDE_ID, slide['source_pdf'], text)
        self.assertIn('I9: b, l, r', note)
        self.assertIn('Id=#4; I2=f; I15=VH; I30=yes; I22=worse; I31=no; I9=b; I26=no; Response=yes', note)
        self.assertEqual(reviewed_table_note(SLIDE_ID, slide['source_pdf'], text + 'changed'), '')
        self.assertEqual(reviewed_table_note(SLIDE_ID, 'other.pdf', text), '')
        self.assertEqual(reviewed_table_note('unreviewed', slide['source_pdf'], text), '')

    def test_changed_reviewed_cell_is_not_emitted_as_source_evidence(self):
        slide = slide_record()
        altered = copy.deepcopy(reviewed_tables._tables())
        altered[SLIDE_ID]['rows'][3][-1] = 'no'
        with patch.object(reviewed_tables, '_tables', return_value=altered):
            self.assertEqual(reviewed_table_note(SLIDE_ID, slide['source_pdf'],
                                                  slide['text_for_embedding']), '')

    def test_extra_table_cannot_evict_an_original_retrieval_hit(self):
        slide = slide_record()
        first = SimpleNamespace(slide_id=SLIDE_ID, source_pdf=slide['source_pdf'],
                                slide_number=6, title=slide['title'], score=.8,
                                text=slide['text_for_embedding'])
        second = SimpleNamespace(slide_id='second', source_pdf='other.pdf',
                                 slide_number=1, title='Second', score=.7, text='Relevant evidence.')
        def raw(hit):
            return f'[{hit.slide_id} | {hit.source_pdf} | PDF page {hit.slide_number} | {hit.title} | score={hit.score:.3f}]\n{hit.text}'
        budget = len(raw(first)) + len(raw(second)) + 12
        context = format_context_method()(SimpleNamespace(max_context_chars=budget), [first, second])
        self.assertLessEqual(len(context), budget)
        self.assertIn('Relevant evidence.', context)
        self.assertNotIn('[Reviewed PDF table transcription:', context)
        roomy = format_context_method()(SimpleNamespace(max_context_chars=6000), [first, second])
        self.assertIn('Relevant evidence.', roomy)
        self.assertIn('[Reviewed PDF table transcription:', roomy)


if __name__ == '__main__':
    unittest.main()
