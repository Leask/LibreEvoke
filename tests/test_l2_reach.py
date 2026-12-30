"""Check the attribution and old-pair crossing accounting."""

import unittest

import numpy as np

from l2_reach import inspect, outcome, realized, summarize


class TestReach(unittest.TestCase):
    def test_decomposition(self):
        scores = np.array([0., 1.])
        grades = np.array([2, 1])
        add = np.array([[2., 0.], [0., 0.], [1., 0.], [0., 1.]])
        drop = np.array([[0., 0.], [0., 2.], [0., 1.], [0., 0.]])
        values = inspect(scores, grades, add, drop)
        value, change, enter, leave = values
        np.testing.assert_allclose(enter + leave, change)
        np.testing.assert_allclose(value[:3], value[0])
        self.assertAlmostEqual(enter[2], leave[2])
        v = outcome(*values)
        self.assertEqual((v['added_only'], v['removed_only'], v['both']), (1, 1, 1))
        self.assertEqual(v['cleaner'], 3)
        self.assertAlmostEqual(v['best'], v['best_loss'])

    def test_mask(self):
        selected = list(range(1, 65))
        a = np.array([1., -1.])
        row = realized(selected, [64, 65], [0, 1], a, -a, .125)
        self.assertEqual((row['moved'], row['helpful'], row['lower']), (1, 1, 1))
        self.assertEqual(realized(selected, [64, 65], [1, 0], a, -a, .5)['moved'], 0)
        rows = [outcome(a, -a, -a, np.zeros(2))] * 199
        stats = summarize(rows, {k: [row] * 199 for k in ('Exchange', 'C', 'Shuffled')})
        self.assertEqual(stats['final']['C']['helpful'], 199)
        self.assertFalse(stats['checks']['realization'])

    def test_no_action(self):
        x = np.ones(2)
        self.assertEqual(outcome(-x, x, x, x)['best_loss'], 0)
        with self.assertRaises(ValueError):
            inspect(x, x, x[None], x[None])
