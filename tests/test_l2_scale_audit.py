"""Saturation diagnostics exclude padding and separate mixed sign rows."""

import unittest

import numpy as np

from l2_scale_audit import audit


class SaturationTest(unittest.TestCase):
    def test_sides(self):
        raw = np.array([[5., 6., -2.], [5., -5., 0.], [-4., -5., 9.], [1., 0., 0.]])
        r = audit(raw, np.array([[2., 1., 0.]] * 4))
        self.assertEqual(r['same'], .5)
        self.assertEqual(r['saturated'], .75)
        self.assertGreater(r['within'][2], r['realized'][2])
