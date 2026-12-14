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
            self.assertIn('omit if it adds little', written)
            self.assertIn('never replace the explanation', written)
            self.assertIn('label decision branches', written)
            self.assertIn('mark made-up examples hypothetical', written)
            self.assertIn('Never invent real or slide data', written)
            self.assertIn('scatter plot for paired numeric relationships', written)
            self.assertIn('bar chart for category comparisons', written)
            self.assertIn('compact Markdown table for a confusion matrix', written)
            self.assertIn('application supplies paths for structured examples', written)
            self.assertIn('label actual and predicted axes', written)
            self.assertIn('regression-tree splits reduce numeric prediction error', written)
            self.assertIn('child totals and class counts must add up to the parent', written)
            self.assertIn('```tutor-tree', written)
            self.assertIn('```tutor-matrix', written)
            self.assertNotIn('Weekend plan', written)
            self.assertNotIn('```tutor-tree', spoken)
            self.assertIn('using information gain', written)
            self.assertIn('never call invented rows course data', written)
            self.assertIn('Replace all placeholder labels', written)
            self.assertIn('Distinguish priors, likelihoods, scores and posteriors', written)
            self.assertIn('Naive Bayes comparisons need class priors', written)
            self.assertIn('```tutor-chart', written)
            self.assertNotIn('```tutor-chart', spoken)
            self.assertNotIn('compact Markdown table for a confusion matrix', spoken)

    def test_written_custom_teaching_instructions_cannot_disable_output_rules(self):
        prompt = compose_prompt(style='socratic', user_query='Explain a tree', output_mode='written',
                                teaching_prompt='Explain with a small practical example.')
        self.assertIn('Explain with a small practical example.', prompt)
        self.assertIn('at most eight nodes', prompt)


if __name__ == '__main__': unittest.main()
