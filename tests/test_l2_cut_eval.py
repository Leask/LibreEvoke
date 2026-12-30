"""Reject apparent exchange gains from a weak control or a hidden cost."""

import unittest

import numpy as np

from l2_cut_eval import decision


class TestExchangeGates(unittest.TestCase):
    def setUp(self):
        x = np.full(16, .77)
        self.rows = {k: (x, x, x) for k in ('zero', 'C', 'Shuffled', 'dense', 'dense_mix')}
        self.rows['Exchange'] = (x, x + .003, x)
        self.result = dict(
            stats={k: dict(strict=.77, known_e_100=.77) for k in self.rows},
            work={k: dict(count=1000, mean=500, p95=800) for k in self.rows})

    def test_identity(self):
        self.assertTrue(decision(self.result, self.rows)['eligible'])
        self.rows['Shuffled'] = self.rows['Exchange']
        self.assertFalse(decision(self.result, self.rows)['eligible'])

    def test_movement_and_cost(self):
        self.result['stats']['Exchange']['known_e_100'] -= .003
        self.result['work']['Exchange']['p95'] += 17
        d = decision(self.result, self.rows)
        self.assertFalse(d['checks']['retention'])
        self.assertFalse(d['checks']['cost'])
        self.assertFalse(d['eligible'])

    def test_changed_support(self):
        self.rows['Shuffled'] = tuple(np.full(16, np.nan) for _ in range(3))
        with self.assertRaises(ValueError):
            decision(self.result, self.rows)


if __name__ == '__main__':
    unittest.main()
