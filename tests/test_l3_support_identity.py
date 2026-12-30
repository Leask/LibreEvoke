"""Independent query-weight replacement and score checks."""

from fractions import Fraction
import unittest

import numpy as np

from l3_support import sparse
from l3_support_identity import (
    TOTAL, exact_product, nearest, order_scores, shifts, validate,
)


class ReplacementTests(unittest.TestCase):
    def test_rational_rounding(self):
        n = np.array([0, 5, 7, 11, 5 ** 40, 5 ** 40 - 1], dtype=object)
        d = np.array([6, 2, 2, 7, 10 ** 15, 10 ** 14], dtype=object)
        actual = nearest(n, d)
        self.assertEqual(actual.tolist(), [round(Fraction(a, b)) for a, b in zip(n, d)])

    def test_leave_one_out_is_by_atom_not_slot(self):
        ids = np.arange(64)[None, :] + np.arange(3)[:, None]
        w = np.full((3, 64), .25)
        w[0, 1], w[1, 0] = .125, .5
        q = sparse((ids, w))
        c, df, alone = shifts(q, q)
        self.assertEqual(alone.sum(), 2)
        self.assertEqual(c['retain'][0], c['rounded'][0])
        self.assertEqual(c['lookup'][0], TOTAL // 64)
        self.assertEqual(c['lookup'][1], c['rounded'][64])
        self.assertEqual(c['lookup'][64], c['rounded'][1])
        self.assertEqual(c['inclusive'][1], c['inclusive'][64])
        self.assertEqual(df[[0, 1, 2]].tolist(), [1, 2, 3])
        self.assertGreater(c['rarity'][0], c['rarity'][1])

    def test_conservative_bound_and_wide_scores(self):
        q = sparse((np.arange(64)[None, :], np.ones((1, 64))))
        v = np.full(64, 2 ** 36 + 3, dtype=np.int64)
        d = sparse((np.tile(np.arange(64), (4, 1)), np.array([
            [1.] * 64, [2.] * 64, [1.] * 64, [1.] + [0.] * 63])))
        m, bound = exact_product(q, d, v)
        self.assertGreater(bound, 2 ** 63)
        self.assertEqual(m[0, 0], 64 * (2 ** 36 + 3) * 2 ** 24)
        validate(q, d, v, m)
        self.assertEqual(order_scores(m).tolist(), [[1, 2, 1, 0]])
        v[0] = 0
        with self.assertRaises(ValueError):
            exact_product(q, d, v)

    def test_integer_validation(self):
        q = sparse((np.arange(2)[None, :], np.array([[.5, .125]])))
        d = sparse((np.array([[0], [1]]), np.array([[.25], [.25]])))
        scores = (q @ d.T).toarray()
        validate(q, d, q.data, scores)
        scores[0, 0] -= 1
        with self.assertRaises(ValueError):
            validate(q, d, q.data, scores)
