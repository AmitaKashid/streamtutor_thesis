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

    def test_expands_common_spoken_abbreviations(self):
        self.assertEqual(speech_text('Use a feature (e.g., temperature), i.e., an input.'),
                         'Use a feature (for example, temperature), that is, an input.')
        self.assertEqual(speech_text('E.g., apples; i. e., fruit; A vs. B; trees, etc.'),
                         'For example, apples; that is, fruit; A versus B; trees, and so on.')
        self.assertEqual(speech_text('I.e., that is what it means.'), 'That is, that is what it means.')
        self.assertEqual(speech_text('Trees, etc., are useful.'), 'Trees, and so on, are useful.')

    def test_does_not_expand_codes_urls_email_or_initials(self):
        original = 'https://example.com/e.g./tree www.e.g.org e.g@example.com `e.g.` `#1` E.G. I2 3.14 C#1'
        self.assertEqual(speech_text(original), original.replace('`', ''))

    def test_reads_binary_answer_and_numbered_example_as_words(self):
        self.assertEqual(speech_text('A yes/no response for patient (#1).'),
                         'A yes or no response for patient (number 1).')
        self.assertEqual(speech_text('#1 is the first example.'), 'number 1 is the first example.')
        self.assertEqual(speech_text('### Heading\n#1 is an example.'), 'Heading. number 1 is an example.')

if __name__ == '__main__':
    unittest.main()
