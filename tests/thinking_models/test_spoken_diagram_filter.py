import unittest
from app.spoken_diagram_filter import SpokenDiagramFilter


def filtered(pieces):
    f = SpokenDiagramFilter()
    return ''.join(f.feed(x) for x in pieces) + f.finish()


class SpokenDiagramFilterTests(unittest.TestCase):
    def test_strips_diagram_at_every_possible_token_boundary(self):
        for language, body in [('mermaid', 'flowchart TD\nA["A"] --> B["B"]'),
                               ('tutor-chart', '{"type":"scatter","data":[[1,2],[3,4]]}'),
                               ('tutor-tree', '{"origin":"hypothetical","rows":[]}'),
                               ('tutor-matrix', '{"origin":"hypothetical","tp":3}'),
                               ('tutor-tree-invalid', '{"rows":[]}')]:
            source = f'Before.\n```{language}\n{body}\n```\nAfter.'
            expected = 'Before.\nAfter.'
            self.assertEqual(filtered(list(source)), expected)
            for i in range(len(source)+1):
                self.assertEqual(filtered([source[:i], source[i:]]), expected, f'{language} split at {i}')

    def test_handles_tildes_crlf_and_unfinished_diagrams(self):
        text = 'First\r\n~~~~Mermaid\r\nflowchart TD\r\nA --> B\r\n~~~~\r\nLast'
        self.assertEqual(filtered(list(text)), 'First\r\nLast')
        self.assertEqual(filtered(['First\n```mermaid\nA --> B\nremaining unclosed']), 'First\n')
        self.assertEqual(filtered(['First\n```tutor-chart\n{"data":']), 'First\n')
        self.assertEqual(filtered(['First\n```tutor-chart extra']), 'First\n')
        self.assertEqual(filtered(['First\n```tutor-tree\n{"rows":']), 'First\n')

    def test_leaves_non_diagram_text_and_code_alone(self):
        for text in ['A natural sentence without a line break.',
                     'Example `x` and ``` inline.\nMore text.',
                     '```python\nprint(42)\n```\nDone.',
                     'A diagram is optional.\n  Another line.',
                     '```mermaidish\nnot a diagram\n```',
                     '```tutor-chartish\nnot a diagram\n```',
                     '```tutor-treeish\nnot a diagram\n```']:
            self.assertEqual(filtered(list(text)), text)

    def test_does_not_buffer_ordinary_first_speech_chunk(self):
        f = SpokenDiagramFilter()
        self.assertEqual(f.feed('A decision tree'), 'A decision tree')
        self.assertEqual(f.feed(' predicts.'), ' predicts.')
        self.assertEqual(f.finish(), '')


if __name__ == '__main__': unittest.main()
