import unittest
from prompts.registry import compose_prompt


class DiagramPromptTests(unittest.TestCase):
    def test_only_written_prompt_requests_optional_supported_diagrams(self):
        for style in ('socratic', 'inquiry', 'adaptive', 'collaborative'):
            spoken = compose_prompt(style=style, user_query='What is a tree?', output_mode='spoken')
            written = compose_prompt(style=style, user_query='What is a tree?', output_mode='written')
            self.assertNotIn('```mermaid', spoken)
            self.assertIn('Do not output diagrams', spoken)
            self.assertIn('```mermaid', written)
            self.assertIn('otherwise use no diagram', written)
            self.assertIn('Never replace the explanation', written)
            self.assertIn('label decision branches', written)
            self.assertIn('State assumptions for hypothetical examples', written)
            self.assertIn('do not invent facts', written)

    def test_written_custom_teaching_instructions_cannot_disable_output_rules(self):
        prompt = compose_prompt(style='socratic', user_query='Explain a tree', output_mode='written',
                                teaching_prompt='Explain with a small practical example.')
        self.assertIn('Explain with a small practical example.', prompt)
        self.assertIn('at most eight nodes', prompt)


if __name__ == '__main__': unittest.main()
