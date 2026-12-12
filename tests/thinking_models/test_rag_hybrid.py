import unittest
from rag.hybrid_retrieval import BM25, reciprocal_rank_fusion, terms


class HybridRetrievalTests(unittest.TestCase):
    def test_normalizes_case_and_accents_without_expanding_identifiers(self):
        self.assertEqual(terms('The naïve I15 and Gini'), ['naive', 'i15', 'gini'])

    def test_sparse_rank_prefers_exact_terms_and_ignores_zero_scores(self):
        index = BM25(['Gini impurity decision tree', 'Bayes conditional probability', 'Gini and Gini'])
        self.assertEqual(index.rank('gini')[0], 2)
        self.assertEqual(index.rank('unfindable'), [])

    def test_empty_documents_are_supported(self):
        self.assertEqual(BM25([]).rank('anything'), [])
        self.assertEqual(BM25(['']).rank('anything'), [])

    def test_rrf_combines_ranks_without_treating_scores_as_confidence(self):
        fused = reciprocal_rank_fusion([0, 1, 2], [1, 3], constant=10, depth=3)
        self.assertEqual([i for i, _ in fused], [1, 0, 3, 2])
        self.assertAlmostEqual(fused[0][1], 1/12 + 1/11)

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ValueError): BM25(['a'], k1=0)
        with self.assertRaises(ValueError): reciprocal_rank_fusion([], [], depth=0)


if __name__ == '__main__':
    unittest.main()
