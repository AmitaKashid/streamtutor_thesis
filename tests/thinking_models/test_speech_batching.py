"""Joining available speech fragments must never wait, reorder or lose text."""
import queue
import unittest

from llm.llmcli.common.speech_batching import join_ready_fragments
from tts.base_engine import StreamingTextChunk


def item(text, at=1.0, final=False):
    return StreamingTextChunk(text=text, flush=True, is_final=final), at


class SpeechBatchingTest(unittest.TestCase):
    def test_joins_available_incomplete_fragments_up_to_sentence_end(self):
        source = queue.Queue()
        source.put(item('uses the data ', 2))
        source.put(item('to classify examples. ', 3))
        source.put(item('Another sentence. ', 4))
        result, pending = join_ready_fragments(item('The tree ', 1), source)
        self.assertEqual(result[0].text, 'The tree uses the data to classify examples. ')
        self.assertEqual(result[1], 1)
        self.assertIsNone(pending)
        self.assertEqual(source.get_nowait()[0].text, 'Another sentence. ')

    def test_candidate_that_exceeds_limit_is_held_before_later_items(self):
        source = queue.Queue()
        source.put(item('large candidate', 2))
        source.put(item('next.', 3))
        result, pending = join_ready_fragments(item('A ', 1), source, max_chars=8)
        self.assertEqual(result[0].text, 'A ')
        self.assertEqual(pending[0].text, 'large candidate')
        self.assertEqual(source.get_nowait()[0].text, 'next.')

    def test_final_empty_or_non_spoken_items_are_not_absorbed(self):
        for value in ('', '😊'):
            with self.subTest(value=value):
                source = queue.Queue()
                source.put(item(value, 2, final=True))
                result, pending = join_ready_fragments(item('First ', 1), source)
                self.assertEqual(result[0].text, 'First ')
                self.assertEqual(pending[0].text, value)
        source = queue.Queue()
        source.put(item('unused'))
        result, pending = join_ready_fragments(item('Done.', final=True), source)
        self.assertTrue(result[0].is_final)
        self.assertIsNone(pending)
        self.assertEqual(source.qsize(), 1)

    def test_final_flag_is_preserved_when_combining(self):
        source = queue.Queue()
        source.put(item('the example.', 2, final=True))
        result, pending = join_ready_fragments(item('Consider ', 1), source)
        self.assertEqual(result[0].text, 'Consider the example.')
        self.assertTrue(result[0].is_final)
        self.assertIsNone(pending)

    def test_empty_queue_does_not_wait(self):
        result, pending = join_ready_fragments(item('First '), queue.Queue())
        self.assertEqual(result[0].text, 'First ')
        self.assertIsNone(pending)


if __name__ == '__main__':
    unittest.main()
