import unittest
from collections import Counter

from l3_lex_work import estimate, work


class WorkTest(unittest.TestCase):
    def test_exact_threshold(self):
        rows = [{'common', 'medium', 'rare'}, {'medium', 'absent'}, set()]
        result = work(rows, Counter(common=50, medium=10, rare=1), 100)
        self.assertEqual(result['total'], 71)
        self.assertEqual(result['median'], 10)
        self.assertEqual(result['zero'], 1)
        self.assertEqual(result['requested'], 4)
        self.assertEqual(result['present'], 3)
        self.assertEqual(result['head']['work'], 50)
        self.assertEqual([result['heavy'][k]['work'] for k in ('1', '10', '50')], [71, 70, 50])

    def test_no_work_no_comparison(self):
        none = work([{'missing'}], Counter(), 10)
        self.assertIsNone(none['heavy']['10']['fraction'])
        self.assertFalse(estimate({'PI': none, 'II': none}))

    def test_nearest_rank(self):
        rows = [{'a'}] * 19 + [{'b'}]
        result = work(rows, Counter(a=5, b=30), 30)
        self.assertEqual(result['p95'], 5)
        self.assertTrue(estimate({'PI': work([set()], Counter(), 30), 'II': result}))

    def test_invalid_df(self):
        with self.assertRaises(ValueError):
            work([{'a'}], Counter(a=11), 10)

    def test_cost_not_document_frequency_alone(self):
        result = work([{'low'}] * 20 + [{'high'}], Counter(high=99, low=5), 100)
        self.assertEqual(result['head']['work'], 100)
        self.assertEqual(result['heavy']['10']['work'], 99)
        self.assertFalse(estimate({'PI': work([set()], Counter(), 100), 'II': result}))


if __name__ == '__main__':
    unittest.main()
