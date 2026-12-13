import unittest
from rag.query_planner import comparison_parts


class ComparisonPlannerTests(unittest.TestCase):
    def test_explicit_comparisons(self):
        self.assertEqual(comparison_parts('Compare decision trees and naive Bayes.'), ('decision trees', 'naive Bayes'))
        self.assertEqual(comparison_parts('What is the difference between decision trees and naive Bayes?'), ('decision trees', 'naive Bayes'))
        self.assertEqual(comparison_parts('Contrast Gini impurity with the silhouette score.'), ('Gini impurity', 'the silhouette score'))
        self.assertEqual(comparison_parts('How are a decision tree and naive Bayes different as classifiers?'), ('a decision tree', 'naive Bayes'))

    def test_ambiguous_or_unrelated_requests_are_not_decomposed(self):
        for query in ('What is a decision tree?', 'Explain A and B and C', 'Compare A and B and C',
                      'Compare "cats and dogs" and birds', 'Compare entropy and entropy', '', 'Explain with example'):
            with self.subTest(query=query):
                self.assertIsNone(comparison_parts(query))


if __name__ == '__main__': unittest.main()
