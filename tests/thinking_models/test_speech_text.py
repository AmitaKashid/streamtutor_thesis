import unittest
from llm.llmcli.common.speech_text import speech_text


class SpeechTextTests(unittest.TestCase):
    def test_speech_removes_basic_formatting(self):
        self.assertEqual(speech_text('### How it works\n- **Root:** begin with all data.'),
                         'How it works. Root: begin with all data.')
        self.assertEqual(speech_text('A `tree` uses [examples](https://example.com).'),
                         'A tree uses examples.')

    def test_chunk_split_delimiters_are_not_spoken(self):
        self.assertEqual(speech_text('**Decision'), 'Decision')
        self.assertEqual(speech_text('tree** is useful.'), 'tree is useful.')

    def test_regular_content_is_preserved(self):
        self.assertEqual(speech_text('C# and model_name cost 2 * 3.'), 'C# and model_name cost 2 times 3.')

    def test_list_items_are_separated_without_rewriting_words_or_numbers(self):
        self.assertEqual(speech_text('- First item\n- Second item\n- Third item.'),
                         'First item. Second item. Third item.')
        self.assertEqual(speech_text('1. First example\n2. Second example'),
                         'First example. Second example')

    def test_heading_with_existing_punctuation_is_not_doubled(self):
        self.assertEqual(speech_text('### **Why?**\nA decision tree.'), 'Why? A decision tree.')

if __name__ == '__main__':
    unittest.main()
