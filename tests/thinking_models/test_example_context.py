"""Exercise example guidance without replacing retrieval or trusting model text."""
import unittest

from app.example_context import example_context
from app.followup_retrieval import followup_retrieval_query
from prompts.registry import compose_prompt


class ExampleContextTests(unittest.TestCase):
    def test_general_questions_use_accessible_examples_even_if_model_mentioned_a_slide(self):
        history = [{'user': 'What is a decision tree?',
                    'assistant': 'On slide six, I2 equals f.'}]
        query = followup_retrieval_query('Explain with an example', history)
        self.assertEqual(example_context(query), 'everyday')
        prompt = compose_prompt(style='socratic', user_query=query,
                                context='Slide table: I2 and I15',
                                example_context=example_context(query))
        self.assertIn('[CONTEXT]\nSlide table: I2 and I15', prompt)
        self.assertIn('self-contained hypothetical example', prompt)
        self.assertIn('do not assume the student has seen it', prompt)

    def test_source_reference_from_student_is_respected_in_current_and_followup_turns(self):
        for question in ('Explain this table', 'Use the lecture notes', 'What does slide 6 show?',
                         'Explain column I2', 'Use my dataset'):
            with self.subTest(question=question):
                self.assertEqual(example_context(question), 'source')
        query = followup_retrieval_query('Explain with an example', [
            {'user': 'Explain decision trees from the slides', 'assistant': 'An answer.'}])
        self.assertEqual(example_context(query), 'source')
        prompt = compose_prompt(style='socratic', user_query=query, context='Evidence',
                                example_context=example_context(query))
        self.assertIn('The student referred to source material', prompt)
        self.assertIn('Do not guess', prompt)

    def test_new_topics_and_requests_to_avoid_sources_do_not_inherit_the_slide(self):
        prior = [{'user': 'Explain the slide', 'assistant': 'Here it is.'}]
        query = followup_retrieval_query('Give an example of a decision tree', prior)
        self.assertEqual(example_context(query), 'everyday')
        for question in ('Explain without the slides', "Don't use the slides", 'Use no table'):
            with self.subTest(question=question):
                self.assertEqual(example_context(question), 'everyday')

    def test_invalid_guidance_cannot_silently_change_the_prompt(self):
        with self.assertRaises(ValueError):
            compose_prompt(style='socratic', user_query='Hi', example_context='unsupported')


if __name__ == '__main__':
    unittest.main()
