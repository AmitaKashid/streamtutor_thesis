import unittest
from scripts.summarize_rag_human_review import summarize


class HumanReviewSummaryTests(unittest.TestCase):
    def test_missing_ratings_are_not_counted_as_zero(self):
        result = summarize([{'question_id':'q1','variant':'candidate','reviewer_id':'r1',
                             'answer_correctness':2,'faithfulness':None}])['variants']['candidate']
        self.assertEqual(result['ratings_0_to_2']['faithfulness'], {'rated':0,'unrated':1,'mean':None})
        self.assertEqual(result['ratings_0_to_2']['answer_correctness']['mean'], 2)

    def test_duplicate_and_invalid_ratings_are_rejected(self):
        row = {'question_id':'q1','variant':'a','reviewer_id':'r1','faithfulness':True}
        with self.assertRaises(ValueError): summarize([row])
        row['faithfulness'] = 1
        with self.assertRaises(ValueError): summarize([row,row])


if __name__ == '__main__': unittest.main()
