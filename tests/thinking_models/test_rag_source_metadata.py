"""The retriever must distinguish PDF pages from printed slide numbers."""
import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]


class SourceMetadataTest(unittest.TestCase):
    def test_context_labels_pdf_page_without_claiming_printed_slide_number(self):
        tree = ast.parse((ROOT / 'rag/rag_retrieve.py').read_text(encoding='utf-8'))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'RagRetriever')
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'format_context')
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
                                 method], type_ignores=[])
        env = {}
        exec(compile(ast.fix_missing_locations(module), '<retriever>', 'exec'), env)
        records = (json.loads(line) for line in (ROOT / 'data/kb/slides_clean.jsonl').open(encoding='utf-8'))
        slide = next(row for row in records if row['slide_id'] == '1_Classification_Unit_DTs_S034')
        self.assertIn('24/25', slide['raw_text'])
        hit = SimpleNamespace(slide_id=slide['slide_id'], source_pdf=slide['source_pdf'],
                              slide_number=slide['slide_number'], title=slide['title'],
                              score=.7, text=slide['text_for_embedding'])
        context = env['format_context'](SimpleNamespace(max_context_chars=6000), [hit])
        self.assertIn('PDF page 34', context)
        self.assertNotIn('| slide 34 |', context)
        self.assertIn('24/25', context)


if __name__ == '__main__':
    unittest.main()
