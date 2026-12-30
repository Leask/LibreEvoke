import unittest

import numpy as np

from l2_breadth import ARMS, contrast, decide


class Exposure(unittest.TestCase):
    def test_interaction(self):
        a = np.arange(10.)
        d = contrast((a, a + 3, a - 1, a))
        self.assertEqual(d['overall']['mean'], 1.)
        self.assertEqual(d['after_a']['mean'], 3.)
        self.assertEqual(d['after_b']['mean'], -1.)

    def test_observed_only(self):
        v = np.array([.5, np.nan, .9])
        self.assertEqual(contrast((v,) * 4)['n'], 2)
        with self.assertRaises(ValueError):
            contrast((v, v, v, v[::-1].copy() + [0, 0, np.nan]))

    def test_direction_and_cost(self):
        keys = (*ARMS, 'C', 'zero')
        stats = {k: dict(strict=.7, known_e_100=.8, ndcg=.80) for k in keys}
        work = {k: dict(count=100, mean=100, p95=100) for k in keys}
        for k in ('AB', 'BA'):
            stats[k]['ndcg'] += .01
        rows = {k: [np.full(8, stats[k]['ndcg'])] * 3 for k in keys}
        self.assertTrue(decide(stats, work, rows)['advance'])
        work['BA']['p95'] = 104
        self.assertFalse(decide(stats, work, rows)['advance'])
        rows['AB'] = [np.full(8, .799)] * 3
        self.assertFalse(decide(stats, work, rows)['checks']['directions'])
