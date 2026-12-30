"""Isolation denominator, exclusions, decision tests."""

import unittest

import numpy as np

from l2_isolation import analyze, compare


class TestBlocks(unittest.TestCase):
    def test_no_self_leak(self):
        before = [dict(loss=1., accuracy=.7)] * 5
        offers = {i: [dict(loss=.8 if i == j else 1.01, accuracy=.9 if i == j else .695)
                      for j in range(5)] for i in range(1, 5)}
        r = compare(offers, before, before, .8)
        self.assertTrue(r['interleaving'] and r['conflict'] and r['own_ok'])
        self.assertAlmostEqual(r['foreign_accuracy'], -.005)
        self.assertAlmostEqual(r['foreign_loss'], .01)
        del offers[1]
        with self.assertRaises(ValueError):
            compare(offers, before, before, .8)

    def test_pre_update(self):
        y = np.tile([3, 2], 20)
        z = np.zeros(40)
        scores = {k: z for k in ['zero', 'Twenty', 'Shuffle', '1', '2', '3', '4']}
        trace = [[0, np.log(2.)] for _ in range(200)]
        trace[40:44] = [[0, .5]] * 4
        r = analyze(y, np.full(20, 2), scores, trace)
        self.assertEqual(r['first'], .5)
        self.assertFalse(r['stats']['interleaving'])
        self.assertFalse(r['stats']['conflict'])


if __name__ == '__main__':
    unittest.main()
