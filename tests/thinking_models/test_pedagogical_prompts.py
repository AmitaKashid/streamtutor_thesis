"""Contract checks for the production teaching prompt composition."""
import json
import unittest
from pathlib import Path

from prompts import adaptive, collaborative, inquiry, socratic
from prompts.common import PROMPT_SET_VERSION, SHARED_POLICY, VOICE_POLICY, WRITTEN_POLICY
from prompts.registry import compose_prompt, get_style_prompt
from app.conversation_context import contextual_user_query


class PedagogicalPromptTests(unittest.TestCase):
    def test_four_modes_share_policy_but_have_distinct_methods(self):
        modules = (socratic, inquiry, adaptive, collaborative)
        self.assertEqual(PROMPT_SET_VERSION, 'pedagogy-v1.7.1')
        self.assertEqual(len({module.METHOD for module in modules}), 4)
        for module in modules:
            with self.subTest(module=module.__name__):
                self.assertEqual(module.SYSTEM_PROMPT.count(SHARED_POLICY), 1)
                self.assertEqual(module.SYSTEM_PROMPT.count(VOICE_POLICY), 1)
                self.assertIn(module.METHOD, module.SYSTEM_PROMPT)
                self.assertNotIn('[STATE:', module.SYSTEM_PROMPT)
                self.assertNotIn('[END]', module.SYSTEM_PROMPT)

    def test_short_initial_explanations_do_not_truncate_explicit_detail_requests(self):
        self.assertIn('two or three short spoken sentences', VOICE_POLICY)
        self.assertIn('not a hard limit', VOICE_POLICY)
        self.assertIn('give the requested depth', VOICE_POLICY)
        self.assertIn('for example', VOICE_POLICY)
        self.assertIn('column names and category labels as opaque', SHARED_POLICY)
        self.assertIn('Never guess cell values', SHARED_POLICY)

    def test_socratic_guidance_is_not_contradicted_by_shared_voice_policy(self):
        self.assertIn('end with one short, topic-specific question', socratic.METHOD)
        self.assertIn('Honor requests for a full answer or no questions', socratic.METHOD)
        self.assertNotIn('add a closing question', VOICE_POLICY)
        for style in ('socratic', 'inquiry', 'adaptive', 'collaborative'):
            prompt = compose_prompt(style=style, user_query='How does a decision tree work?', context='Evidence.')
            self.assertLess(prompt.index('[USER]'), prompt.index('[TEACHING TURN GUIDANCE]'))
            self.assertLess(prompt.index('[TEACHING TURN GUIDANCE]'), prompt.index('[ASSISTANT]'))
        self.assertNotEqual(socratic.TURN_CUE, inquiry.TURN_CUE)

    def test_question_history_and_rag_survive_composition(self):
        history = 'Turn 1\nUser: My dataset has 73 positive records.\nAssistant: Understood.'
        query = contextual_user_query('How many positives?', history, earlier_omitted=True)
        for style in ('socratic', 'inquiry', 'adaptive', 'collaborative'):
            with self.subTest(style=style):
                prompt = compose_prompt(style=style, user_query=query, context='A decision tree splits data.')
                self.assertIn(history, prompt)
                self.assertIn('How many positives?', prompt)
                self.assertIn('earlier messages may be missing', prompt)
                self.assertIn('[CONTEXT]\nA decision tree splits data.', prompt)
                self.assertTrue(prompt.index('[SYSTEM]') < prompt.index('[CONTEXT]') < prompt.index('[USER]'))

    def test_no_rag_does_not_create_empty_context_or_profile(self):
        p = compose_prompt(style='adaptive', user_query='Please explain entropy', context=None)
        self.assertNotIn('[CONTEXT]', p)
        self.assertIn('When no course material is supplied', p)
        self.assertNotIn('{level}', p)
        self.assertNotIn('{mastery}', p)
        self.assertIn('[USER]\nPlease explain entropy', p)

    def test_baseline_retains_original_prompt_layout(self):
        from scripts.measure_teaching_prompt_tokens import BASELINE, CONTEXT, QUESTION, compose_baseline
        baseline = json.loads(BASELINE.read_text(encoding='utf-8'))
        for style in ('socratic', 'inquiry', 'adaptive', 'collaborative'):
            instruction = baseline['style_prompts'][style]
            expected = f'[SYSTEM]\n{instruction.strip()}\n\n[CONTEXT]\n{CONTEXT}\n\n[USER]\n{QUESTION}\n\n[ASSISTANT]\n'
            self.assertEqual(compose_baseline(instruction), expected)

    def test_invalid_style_remains_explicit(self):
        with self.assertRaises(ValueError):
            get_style_prompt('unknown')

    def test_each_style_and_custom_method_supports_both_output_modes(self):
        for style in ('socratic', 'inquiry', 'adaptive', 'collaborative'):
            for custom in (None, 'Use examples about bicycles.'):
                for mode, expected, other in (('spoken', VOICE_POLICY, WRITTEN_POLICY),
                                              ('written', WRITTEN_POLICY, VOICE_POLICY)):
                    with self.subTest(style=style, custom=custom, mode=mode):
                        prompt = compose_prompt(style=style, user_query='Explain entropy.',
                                                context='Evidence.', teaching_prompt=custom, output_mode=mode)
                        self.assertEqual(prompt.count(SHARED_POLICY), 1)
                        self.assertEqual(prompt.count(expected), 1)
                        self.assertNotIn(other, prompt)
                        self.assertIn('[CONTEXT]\nEvidence.', prompt)
                        self.assertIn('[OUTPUT FORMAT]', prompt)
                        self.assertLess(prompt.index('[OUTPUT FORMAT]'), prompt.index('[ASSISTANT]'))
                        if custom:
                            self.assertIn(custom, prompt)
        for mode in ('invalid', None, []):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                compose_prompt(style='socratic', user_query='Hi', output_mode=mode)

    def test_style_methods_have_distinct_scaffolds_and_respect_student_requests(self):
        # These are prompt contracts, not claims about generated learning outcomes.
        self.assertIn('If they ask for an example, give a concrete, consistent example', socratic.METHOD)
        self.assertIn('without the slides', inquiry.METHOD)
        self.assertIn('do not claim a test was run or invent evidence', inquiry.METHOD)
        self.assertIn('avoid guessing their level', adaptive.METHOD)
        self.assertIn('Never invent a learner profile', adaptive.METHOD)
        self.assertIn('Do not agree merely to be polite', collaborative.METHOD)
        for module in (socratic, inquiry, adaptive, collaborative):
            with self.subTest(style=module.__name__):
                self.assertIn('Goal:', module.METHOD)
                self.assertIn('no questions', module.METHOD)
                self.assertIn('full', module.METHOD)
                self.assertLessEqual(len(module.METHOD), 3000)

if __name__ == '__main__':
    unittest.main()
