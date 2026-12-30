"""Coverage on a pool is not slate recall."""

import unittest

import numpy as np

from l2_bank_eval import account, compare, lexical, score
from l2_bank_judge import dense_shards
from l2_budget import lexical as original


class TestPool(unittest.TestCase):
    def test_dense_title_offset_not_query_index(self):
        sizes = np.r_[4, 5, np.full(32, 3), 7]
        chunks = list(dense_shards(sizes, 2))
        self.assertEqual([(i, len(n), a) for i, n, a in chunks], [(2, 32, 9), (34, 1, 105)])

    def test_oov_df(self):
        q, d = lexical(['ab', 'ab'], ['xy', 'ab'], ['xy', 'ab'])
        scores = (q @ d.T).toarray()
        self.assertAlmostEqual(scores[0, 0], np.log(6.))
        expected = original(['ab', 'xy', 'ab'], ['ab', 'ab', 'xy', 'ab'],
                            np.array([2, 1, 1]), 1, 'jp')
        np.testing.assert_allclose(np.diag(scores), expected[2:])
        self.assertEqual(account(q, d, (q, d))['count'], 4)

    def test_pool_ties(self):
        grade = np.tile([0, 3], 60)
        sizes = np.full(60, 2)
        matrix = np.zeros((60, 120))
        result, row = score(matrix, np.zeros(120), grade, sizes)
        self.assertAlmostEqual(result['known_e_100'], 100 / 120)
        self.assertAlmostEqual(result['irrelevant_100'], 1 / 120)
        self.assertAlmostEqual(result['unknown_10'], 118 / 120)
        keys = ['Real', 'zero', 'C', 'Anchor', 'Permuted', 'dense', 'dense_mix']
        work = {k: dict(count=1, mean=2, p95=3) for k in keys}
        d = compare(dict.fromkeys(keys, result), work, dict.fromkeys(keys, row))
        self.assertFalse(d['eligible'])
        matrix[0, 0] = 1.
        with self.assertRaises(ValueError):
            score(matrix, np.zeros(120), grade, sizes)


if __name__ == '__main__':
    unittest.main()
