"""L2.2a synthetic identity, supervision and monotone budget checks."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from l2_budget import calibrate, cost, gates, identities, lexical, match, support


class BudgetTest(unittest.TestCase):
    def test_collision(self):
        rows = [(1, 1, [('p', 2)]), (2, 1, [('r', 3)])]
        roles = identities({'jp': (['A B', 'C'], rows)}, 1)
        self.assertNotEqual(*roles['jp'])
        with self.assertRaises(ValueError):
            identities({'jp': (['A B', 'b a'], rows)}, 1)
        rows[1] = (2, 1, [('r', 2)])
        with self.assertRaises(ValueError):
            identities({'jp': (['a', 'b'], rows)}, 1)

    def test_ceiling(self):
        q = csr_matrix(np.eye(3))
        d = csr_matrix([[3., 2., 1.], [1., 3., 2.]])
        self.assertEqual(match(q, d, cost(q, d), 3), (3, None))
        for ceiling in ([4, 3, 3], [6, 1.5, 3], [6, 3, 1.5]):
            k, violation = match(q, d, np.array(ceiling), 3)
            self.assertEqual(k, 1 if ceiling[-1] == 1.5 else 2)
            self.assertGreater(max(violation), 1.)
        with self.assertRaises(ValueError):
            match(q, d, np.array([1., 1., 1.]), 3)

    def test_fit_lexicon(self):
        def run(last):
            return lexical(['xx', 'xx'], ['xx', 'xx yy', last],
                           np.array([2, 1]), 1, 'jp')
        np.testing.assert_equal(run('xx')[0:2], run('yy')[0:2])
        self.assertGreater(run('xx')[2], run('yy')[2])

    def test_degenerate(self):
        y = np.array([3, 0, 3, 0])
        with self.assertRaises(ValueError):
            calibrate(dict(english=y, matched=-y, lexical=y), y, np.array([2, 2]))

    def test_teacher_ties(self):
        y = np.array([3, 3, 0, 1, 1])
        t = np.array([2., 3., 3., 3., 4.])
        self.assertEqual(support(y, t, np.array([3, 2])),
                         dict(strict=1, groups=2, both=1, pairs=2, conflict=1, tie=1))

    def test_market_gate(self):
        fit = dict(support=dict(both=256))
        c = {k: dict(mean=.01) for k in
             ('matched-english', 'matched_mix-english_mix', 'teacher-matched_mix')}
        dev = dict(support=dict(both=128), ratio=[1., 1., 1.], contrasts=c)
        self.assertFalse(all(gates('es', fit, dev).values()))
        self.assertTrue(all(gates('jp', fit, dev).values()))
        dev['ratio'][2] = 1.06
        self.assertFalse(all(gates('jp', fit, dev).values()))


if __name__ == '__main__':
    unittest.main()
