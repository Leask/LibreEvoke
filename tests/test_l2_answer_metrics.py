"""Synthetic tie, zero-score, and graded denominator tests."""

import unittest

import numpy as np

from l2_answer_metrics import FIELDS, NAMES, metrics, reference, summarize


class ReadoutTest(unittest.TestCase):
    def test_boundaries(self):
        for n in (3, 10, 100, 101, 700):
            rng = np.random.default_rng(n)
            for _ in range(10):
                s = rng.integers(0, 6, n).astype(float)
                i = rng.choice(len(s), min(n, 17), replace=False)
                grade = rng.integers(1, 5, len(i))
                choice = grade == 4
                np.testing.assert_allclose(metrics(s, i, grade, choice),
                                           reference(s, i, grade, choice), atol=1.e-13)

    def test_unreturned(self):
        s = np.zeros(1000)
        i = np.arange(2)
        y = np.array([4, 2])
        pick = y == 4
        np.testing.assert_array_equal(metrics(s, i, y, pick), [0., 0., 0., 0., 0., .5])
        s[0] = 1.
        out = metrics(s, i, y, pick)
        self.assertLess(out[0], 1.)
        self.assertEqual(out[1], 1.)
        self.assertEqual(out[4], 0.)
        self.assertEqual(out[5], 1.)
        s[:] = 1.
        self.assertAlmostEqual(metrics(s, i, y, pick)[1], .1)

    def test_controls(self):
        data = {k: np.full((32, len(FIELDS)), .5) for k in NAMES}
        cost = dict.fromkeys(NAMES, 120)
        data['Relative'][:, 0] += .01
        self.assertTrue(summarize(data, cost)['summary']['advance'])
        data['Shuffle'][:, 0] += .01
        self.assertFalse(summarize(data, cost)['summary']['advance'])
        data['Shuffle'][:, 0] -= .01
        data['Relative'][:, 1] -= .01
        self.assertFalse(summarize(data, cost)['summary']['advance'])
