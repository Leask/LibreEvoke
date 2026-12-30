"""Reject apparent basis gains from a weak control or a hidden cost."""

import unittest

import numpy as np

from l2_basis_eval import decision


class TestAlignGates(unittest.TestCase):
    def setUp(self):
        x = np.full(16, .77)
        self.rows = {k: (x, x, x) for k in ('zero', 'C', 'Scramble', 'dense', 'dense_mix')}
        self.rows['Align'] = (x, x + .003, x)
        self.fit = {k: dict(rest=dict(loss=.4 if k == 'Align' else .5)) for k in self.rows}
        self.result = dict(
            stats={k: dict(strict=.77, known_e_100=.77) for k in self.rows},
            work={k: dict(count=1000, mean=500, p95=800) for k in self.rows})

    def test_identity(self):
        self.assertTrue(decision(self.result, self.rows, self.fit)['eligible'])
        self.rows['Scramble'] = self.rows['Align']
        self.assertFalse(decision(self.result, self.rows, self.fit)['eligible'])

    def test_pilot_only(self):
        self.fit['Align']['rest']['loss'] = .5
        d = decision(self.result, self.rows, self.fit)
        self.assertFalse(d['checks']['transfer_fit'])
        self.assertFalse(d['eligible'])

    def test_movement_and_cost(self):
        self.result['stats']['Align']['known_e_100'] -= .003
        self.result['work']['Align']['p95'] += 17
        d = decision(self.result, self.rows, self.fit)
        self.assertFalse(d['checks']['retention'])
        self.assertFalse(d['checks']['cost'])
        self.assertFalse(d['eligible'])

    def test_changed_support(self):
        self.rows['Scramble'] = tuple(np.full(16, np.nan) for _ in range(3))
        with self.assertRaises(ValueError):
            decision(self.result, self.rows, self.fit)


if __name__ == '__main__':
    unittest.main()
