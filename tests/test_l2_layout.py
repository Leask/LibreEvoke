"""Negative control: do not conflate changed values with changed support."""

import unittest

import numpy as np
from scipy import sparse

from l2_layout import changed, effects


class LayoutTest(unittest.TestCase):
    def test_changed(self):
        a = sparse.csr_matrix([[0., 1.], [2., 0.]])
        b = sparse.csr_matrix([[1., 0.], [1., 0.]])
        self.assertEqual(changed(a, b), dict(values=3, support=2, rows=2, support_rows=1))

    def test_cancel(self):
        a = np.array([0., 0., np.nan])
        x = a + np.array([1., -1., 0.])
        t = effects(a, x, a, x + .5)
        self.assertEqual(t['q']['absolute'], 1.)
        self.assertEqual(t['q']['mean'], 0.)
        self.assertEqual(t['interaction']['mean'], .5)
        self.assertEqual(t['query_share']['mean'] + t['document_share']['mean'], t['both']['mean'])
        with self.assertRaises(ValueError):
            effects(a, x, a, np.zeros_like(x))
