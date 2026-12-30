"""Local synthetic checks; no model, database, corpus or result reads."""

import unittest

import numpy as np

from l2_reference_metrics import centered, coefficient, signed


def truth(ids=(0, 1), labels=(3, 1)):
    return np.array(ids), np.array(labels), np.zeros(len(ids), bool)


class DenseMetrics(unittest.TestCase):
    def test_negative_and_zero_are_hits(self):
        v = -np.arange(120, dtype=float) - 1.
        for shift in (0., 1., 7.):
            np.testing.assert_allclose(signed(v + shift, truth(), True), [1., 1., .2, 1.])

    def test_every_id_tied(self):
        x = sum(1. / np.log2(2. + r) for r in range(10))
        for score in (-.1, 0., .01):
            row = np.full(125, score)
            np.testing.assert_allclose(signed(row, truth(), True), [x / 125, .8, .016, .5])

    def test_ties_at_both_cutoffs(self):
        v = -np.arange(120, dtype=float)
        v[9:13] = v[9]
        v[98:106] = v[98]
        for pos, ref in ((12, [1. / np.log2(11.) / 4., 1., .025, 1.]),
                         (103, [0., .25, 0., 1.])):
            np.testing.assert_allclose(signed(v, truth((pos, 119)), True), ref)

    def test_random_signed_and_repeated_slots(self):
        rng = np.random.default_rng(125)
        for m in (11, 119, 1002):
            ids = rng.choice(m, 11, replace=False)
            gold = truth(ids, [1, 3] * 5 + [1])
            for _ in range(9):
                scores = rng.integers(-7, 2, m).astype(float)
                signed(scores[rng.integers(0, m, size=m)], gold, True)
        signed(np.arange(22.), truth(range(22), [1, 3] * 11), True)

    def test_fail_closed(self):
        for labels in (truth((0, 0)), truth((-1, 0)), truth(labels=(3, 3))):
            with self.assertRaises(ValueError):
                signed(np.ones(3), labels)
        with self.assertRaises(ValueError):
            signed(np.array([-.1, 0., np.nan]), truth())

    def test_single_global_ratio(self):
        a = [centered([1., 3.]), centered([22., 22.])]
        b = [centered([4., 4.]), centered([1., 5.])]
        self.assertEqual(coefficient(a, b), .5)
        for other in ([0., 0.], [1.], [0., np.inf], [-1., 1.]):
            with self.assertRaises(ValueError):
                coefficient(a, other)
