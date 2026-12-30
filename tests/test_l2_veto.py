"""No teacher or downloads needed for the veto decision."""

import unittest

import numpy as np

from l2_veto import DOMAINS, NAMES, credit, inspect, panel, report


def trial(hidden, mass):
    return dict(docs=[0, 1], hidden=hidden, hybrid=[2., 1.], lexical=[2., 0.], mass=mass)


class VetoTest(unittest.TestCase):
    def test_credit(self):
        self.assertEqual(credit([1, 1, 0], 0), .5)
        self.assertEqual(credit([1, 1, 0], 2), 0.)
        self.assertRaises(ValueError, credit, [0., np.nan], 1)

    def test_sharing_and_control(self):
        cases = [dict(key=k, source=s, trials=[trial(1, 1.), trial(0, 3.)])
                 for k, s in [(4, 'x'), (7, 'y'), (1, 'x'), (9, 'y')]]
        pairs, index, stop = panel(cases)
        self.assertEqual(len(pairs), 10)
        self.assertEqual(stop[-1], 10)
        self.assertEqual(pairs[index[4, 0]].tolist(), [[4, 0], [-1, 0], [1, 0]])
        self.assertEqual(pairs[index[7, 1]].tolist(), [[7, 1], [-1, 1], [9, 1]])
        lut = {k: np.array([k[1], 1., -k[1]]) for k in index}
        cases[0]['trials'].pop()
        hit, mass = inspect(cases, lut)
        self.assertEqual(len(hit), 4)
        self.assertEqual(len(mass), 7)
        self.assertEqual(hit[0].tolist(), [1., .5, 0., 0., 1., 0., .5])
        np.testing.assert_allclose(hit[1:], .5)

    def test_gate(self):
        labels = np.repeat(DOMAINS, 7)
        values = np.zeros((len(labels), len(NAMES)))
        values[:, 0] = 1.
        m = np.column_stack((np.ones(len(labels)), values))
        self.assertTrue(report(values, m, labels)['summary']['advance'])
        values[:, 2] = 1.
        self.assertFalse(report(values, m, labels)['summary']['advance'])
