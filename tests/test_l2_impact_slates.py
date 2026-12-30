"""No CUDA or external sources."""

import unittest

import numpy as np
from scipy import sparse

from l2_impact_slates import setup, slate


class SlateTest(unittest.TestCase):
    def test_slates(self):
        row = np.ones(32)
        ids, tau = slate(row, [4, 1, 18])
        self.assertEqual(tau, .01)
        self.assertEqual(list(ids), [k for k in range(18) if k not in (1, 4)] + [4, 1, 18])
        with self.assertRaisesRegex(ValueError, 'Positive set'):
            slate(row, [2, 2])

    def test_crossfit(self):
        roles = dict(ids=list(range(10)), folds=list(range(5)) * 2, groups=list(range(10)),
                     gold=[[0, 3], [1]] * 5)
        ones = sparse.csr_matrix(np.ones((10, 2), dtype=float))
        d = sparse.csr_matrix(np.ones((35, 2), dtype=float))
        before = setup(roles, ones, d, ones, d)
        changed = ones.copy()
        changed.data[:2] = 4.
        after = setup(roles, changed, d, ones, d)
        self.assertEqual(before['alpha'][0], after['alpha'][0])
        self.assertGreater(after['alpha'][1], before['alpha'][1])
        self.assertFalse(before['valid'][1, -1])
        self.assertEqual(before['frozen'][0, 1, -1], 0.)
        self.assertTrue((before['work'] == 140).all())
