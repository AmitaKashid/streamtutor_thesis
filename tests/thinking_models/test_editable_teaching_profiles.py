"""Exercise the editable-method contract without LLM or speech models."""
import unittest
from types import SimpleNamespace

from prompts.common import SHARED_POLICY, VOICE_POLICY
from prompts.registry import compose_prompt, get_style_method
from prompts.teaching_profiles import (
    MAX_PROMPT_CHARS, available_profiles, make_profile, profile_metadata, update_profile,
)


class EditableTeachingProfilesTests(unittest.TestCase):
    def test_catalog_exposes_only_four_editable_methods(self):
        catalog = available_profiles()
        self.assertEqual({row['id'] for row in catalog['styles']},
                         {'socratic', 'adaptive', 'inquiry', 'collaborative'})
        self.assertEqual(catalog['max_characters'], MAX_PROMPT_CHARS)
        for row in catalog['styles']:
            self.assertEqual(row['default_prompt'], get_style_method(row['id']))
            self.assertNotIn(SHARED_POLICY, row['default_prompt'])
            self.assertNotIn(VOICE_POLICY, row['default_prompt'])

    def test_custom_method_replaces_only_the_selected_style_and_its_stock_cue(self):
        custom = 'Give a detailed example about bikes. Do not ask a question.'
        for style in ('socratic', 'adaptive', 'inquiry', 'collaborative'):
            with self.subTest(style=style):
                result = compose_prompt(style=style, user_query='Explain entropy.',
                                        context='Course evidence.', teaching_prompt=custom)
                self.assertIn(custom, result)
                self.assertNotIn(get_style_method(style), result)
                self.assertIn(SHARED_POLICY, result)
                self.assertIn(VOICE_POLICY, result)
                self.assertIn('[CONTEXT]\nCourse evidence.', result)
                self.assertNotIn('normally end with one specific reasoning question', result)
                self.assertNotIn('self-contained hypothetical example. You may use retrieved', result)

    def test_unmodified_or_blank_method_keeps_default_prompt_exactly(self):
        for style in ('socratic', 'adaptive', 'inquiry', 'collaborative'):
            baseline = compose_prompt(style=style, user_query='Hello', context='Evidence')
            self.assertEqual(baseline, compose_prompt(style=style, user_query='Hello',
                                                      context='Evidence', teaching_prompt='  '))
            self.assertEqual(baseline, compose_prompt(style=style, user_query='Hello',
                                                      context='Evidence', teaching_prompt=get_style_method(style)))

    def test_snapshot_is_immutable_and_metadata_does_not_expose_custom_text(self):
        before = SimpleNamespace(teaching_style='socratic', teaching_prompt=None, llm_model='qwen')
        running_turn = before
        next_turn = update_profile(before, 'socratic', 'Use examples about bicycles.')
        self.assertIsNone(running_turn.teaching_prompt)
        self.assertEqual(next_turn.llm_model, 'qwen')
        self.assertEqual(next_turn.teaching_prompt, 'Use examples about bicycles.')
        metadata = profile_metadata(next_turn.teaching_style, next_turn.teaching_prompt)
        self.assertTrue(metadata['custom'])
        self.assertEqual(len(metadata['method_sha256']), 64)
        self.assertNotIn('bicycles', str(metadata))
        reset = update_profile(next_turn, 'socratic', None)
        self.assertIsNone(reset.teaching_prompt)
        self.assertNotEqual(metadata['method_sha256'], profile_metadata('socratic', None)['method_sha256'])

    def test_invalid_values_are_rejected_without_truncating(self):
        for bad in (12, {}, ['text'], 'x' * (MAX_PROMPT_CHARS + 1), 'one\x00two'):
            with self.subTest(value=repr(bad)[:40]), self.assertRaises(ValueError):
                make_profile('socratic', bad)
        with self.assertRaises(ValueError):
            make_profile('missing', None)
        with self.assertRaises(ValueError):
            compose_prompt(style='socratic', user_query='Hi', teaching_prompt='x' * (MAX_PROMPT_CHARS + 1))
        self.assertEqual(make_profile('socratic', 'x' * MAX_PROMPT_CHARS)[1], 'x' * MAX_PROMPT_CHARS)


if __name__ == '__main__':
    unittest.main()
