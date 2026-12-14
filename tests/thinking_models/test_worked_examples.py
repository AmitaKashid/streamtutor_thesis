"""Regression cases from reported visual/prose disagreement."""
import json
import unittest
from app.worked_examples import WorkedExampleFilter, MatrixTableFilter, parse_tree, parse_matrix, tree_explanation, wants_question

MEDICAL = {'origin':'hypothetical','title':'Medical Diagnosis','features':['Fever','Cough'],'target':'Ill',
           'rows':[['High','Yes','Ill'],['High','No','Ill'],['Low','Yes','Healthy'],
                   ['Low','No','Healthy'],['Medium','Yes','Ill'],['Medium','No','Healthy']]}
FLU = {'origin':'hypothetical','title':'Flu Detection','features':['Symptoms'],'target':'Class',
       'rows':[['Cough,Fever','Flu']]*4 + [['SoreThroat','NoFlu']]*12}


def block(name, payload, fence='```'):
    return fence + name + '\n' + json.dumps(payload) + '\n' + fence + '\n'


def apply(text, **kwargs):
    filt = WorkedExampleFilter(**kwargs)
    output = ''.join(filt.feed(ch) for ch in text) + filt.finish()
    return output, filt


class WorkedExampleTests(unittest.TestCase):
    def test_exact_reported_case_uses_computed_paths_and_quarantines_contradiction(self):
        text = ('A small hypothetical classification example.\n' + block('tutor-tree', MEDICAL)
                + 'Medium fever always predicts Healthy.\n')
        result, filt = apply(text, question='Explain with another example', style='socratic')
        self.assertIn('```tutor-tree', result)
        self.assertIn('`Fever` = `Medium` and `Cough` = `Yes` leads to `Ill`', result)
        self.assertIn('`Fever` = `Medium` and `Cough` = `No`', result)
        self.assertIn('**Try it:**', result)
        self.assertNotIn('Medium fever always predicts Healthy', result)
        self.assertIn('Additional model text was omitted', result)
        self.assertTrue(filt.omitted_content)

    def test_explicit_prior_conflict_is_flagged_even_if_the_provider_sends_one_chunk(self):
        source = 'Fever = Medium and Cough = Yes predicts Healthy.\n' + block('tutor-tree', MEDICAL)
        f = WorkedExampleFilter('Explain with an example')
        output = f.feed(source) + f.finish()
        self.assertIn('earlier model statement conflicts', output)
        self.assertIn('leads to `Ill`', output)
        question = 'Does Fever = Medium and Cough = Yes predict Healthy?\n' + block('tutor-tree', MEDICAL)
        f = WorkedExampleFilter('Explain with an example')
        self.assertNotIn('earlier model statement conflicts', f.feed(question) + f.finish())

    def test_all_token_boundaries_and_last_fence_without_newline(self):
        source = 'A decision tree learns rules.\n' + block('tutor-tree', MEDICAL).rstrip('\n')
        expected, _ = apply(source, question='Explain a decision tree')
        for i in range(len(source)+1):
            filt = WorkedExampleFilter('Explain a decision tree')
            output = filt.feed(source[:i]) + filt.feed(source[i:]) + filt.finish()
            self.assertEqual(output, expected, f'split at {i}')
        self.assertIn('leads to `Ill`', expected)
        filt = WorkedExampleFilter('Explain a decision tree')
        self.assertEqual(filt.feed('A decision tree'), 'A decision tree')

    def test_matrix_question_does_not_render_unrelated_oversized_tree(self):
        matrix = ('| Actual / Predicted | Positive | Negative |\n|---|---|---|\n'
                  '| Positive | TP: 4 | FN: 0 |\n| Negative | FP: 4 | TN: 8 |\n')
        result, filt = apply('A confusion matrix.\n' + block('tutor-tree', FLU) + matrix,
                             question='what is confusion matrix?')
        self.assertNotIn('tutor-tree', result)
        self.assertIn('FP: 4', result)
        self.assertTrue(filt.omitted_inappropriate)
        self.assertNotIn('unrelated tree was omitted', result)

    def test_matrix_spec_produces_correct_table_and_question(self):
        example = {'origin':'hypothetical','positive':'Flu','negative':'No flu','tp':4,'fn':0,'fp':4,'tn':8}
        result, _ = apply('A matrix compares actual and predicted labels.\n' + block('tutor-matrix', example)
                          + 'Now recall must increase beyond 100%.', question='What is a confusion matrix?')
        self.assertIn('| `Flu` | TP: 4 | FN: 0 |', result)
        self.assertIn('| `No flu` | FP: 4 | TN: 8 |', result)
        self.assertIn('actual `No flu` is predicted as `Flu`', result)
        self.assertNotIn('beyond 100%', result)

    def test_existing_matrix_table_retains_cells_and_replaces_wrong_question(self):
        table = ('| True Membership \\ Predicted | Predicted Positive (Flu) | Predicted Negative (No Flu) |\n'
                 '| :--- | :--- | :--- |\n| Actual Positive (Flu) | TP: 4 | FN: 0 |\n'
                 '| Actual Negative (No Flu) | FP: 4 | TN: 8 |\n')
        text = 'A binary matrix.\n\n' + table + '\nWhich cell increases most if recall improves past 100%?'
        filt = MatrixTableFilter('what is a confusion matrix?')
        output = ''.join(filt.feed(ch) for ch in text) + filt.finish()
        self.assertIn(table.strip(), output)
        self.assertIn('actual negative case is predicted positive', output)
        self.assertNotIn('recall improves past', output)
        self.assertIn('Additional model text was omitted', output)
        for i in range(len(text)+1):
            f = MatrixTableFilter('what is a confusion matrix?')
            self.assertEqual(f.feed(text[:i]) + f.feed(text[i:]) + f.finish(), output, f'split at {i}')

    def test_matrix_table_checks_axes_without_silently_correcting_invalid_data(self):
        invalid = ('| Actual / Predicted | Positive | Negative |\n|---|---|---|\n'
                   '| Positive | TP: 4 | FP: 0 |\n| Negative | FN: 4 | TN: 8 |\nEnd.')
        f = MatrixTableFilter('explain confusion matrix')
        self.assertEqual(f.feed(invalid) + f.finish(), invalid)
        code = '```text\n' + invalid + '\n```\nAfter.'
        f = MatrixTableFilter('explain confusion matrix')
        self.assertEqual(''.join(f.feed(c) for c in code) + f.finish(), code)
        reversed_axes = ('| Predicted / Actual | Positive | Negative |\n|---|---|---|\n'
                         '| Positive | 4 | 4 |\n| Negative | 0 | 8 |\nKeep this explanation.')
        f = MatrixTableFilter('explain confusion matrix')
        self.assertEqual(f.feed(reversed_axes) + f.finish(), reversed_axes)

    def test_matrix_filter_does_not_change_other_queries(self):
        text = '| Actual / Predicted | Positive | Negative |\n|---|---|---|\n| Positive | TP: 4 | FN: 0 |\n| Negative | FP: 4 | TN: 8 |\nAfter.'
        f = MatrixTableFilter('Tell me about neural networks')
        self.assertEqual(f.feed(text) + f.finish(), text)

    def test_style_custom_instructions_and_no_questions_are_respected(self):
        source = 'Example.\n' + block('tutor-tree', MEDICAL)
        for kwargs in ({'question':'Explain this without questions','style':'socratic'},
                       {'question':'Explain','style':'adaptive'},
                       {'question':'Explain','style':'socratic','custom':True}):
            result, _ = apply(source, **kwargs)
            self.assertNotIn('**Try it:**', result)
        self.assertFalse(wants_question('socratic', False, "Don't ask me questions"))
        self.assertFalse(wants_question('socratic', False, 'Explain without asking a question'))

    def test_explicit_no_visual_source_and_detailed_requests(self):
        source = 'Before.\n' + block('tutor-tree', MEDICAL) + 'After.\n'
        no_visual, _ = apply(source, question='Explain with no diagrams')
        self.assertNotIn('tutor-tree', no_visual)
        self.assertIn('After.', no_visual)
        source_case, _ = apply(source, question='Show the tree from my slides', source_requested=True)
        self.assertNotIn('```tutor-tree', source_case)
        self.assertIn('not a verified course tree', source_case)
        self.assertNotIn('After.', source_case)
        detailed, _ = apply(source, question='Explain in detail')
        self.assertIn('After.', detailed)
        self.assertIn('Further model text is not checked', detailed)
        self.assertNotIn('**Try it:**', detailed)
        requested_parts, _ = apply(source, question='What is a decision tree and pruning?')
        self.assertIn('After.', requested_parts)
        self.assertIn('Further model text is not checked', requested_parts)
        no_visual_custom, _ = apply(source, question='Explain', custom=True, instructions='Do not show any diagrams')
        self.assertNotIn('tutor-tree', no_visual_custom)
        self.assertIn('After.', no_visual_custom)

    def test_invalid_input_is_not_silently_rendered_as_verified(self):
        source = block('tutor-tree', {**MEDICAL, 'rows':MEDICAL['rows']*3}) + 'Rest.\n'
        result, _ = apply(source, question='Explain decision trees')
        self.assertIn('```tutor-tree-invalid', result)
        self.assertIn('Rest.', result)
        self.assertIsNone(parse_tree(json.dumps(FLU)))
        self.assertIsNone(parse_matrix(json.dumps({'origin':'hypothetical','positive':'A','negative':'B','tp':True,'fn':0,'fp':0,'tn':1})))
        self.assertIsNone(parse_matrix(json.dumps({'origin':'hypothetical','positive':'A','negative':'A','tp':1,'fn':0,'fp':0,'tn':1})))

    def test_nonvisual_code_and_ordinary_text_are_preserved(self):
        for text in ['Plain text with no newline.', 'First\n```python\nprint(1)\n```\nLast',
                     'First\n```tutor-treeish\nignored\n```\nLast']:
            result, _ = apply(text, question='Explain')
            self.assertEqual(result, text)


if __name__ == '__main__': unittest.main()
