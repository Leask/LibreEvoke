import unittest

import numpy as np

from l2_metrics import one
from l2_order_parts import split
from l2_rank_audit import decompose, metrics


class Audit(unittest.TestCase):
    def test_ties(self):
        rng = np.random.default_rng(103)
        y = np.tile([0, 1, 2, 3], 6)
        for _ in range(5):
            z = rng.integers(4, size=len(y))
            t = rng.standard_normal(len(y))
            m = metrics(z, y, t)
            np.testing.assert_allclose(m[2:], one(z, y))
            np.testing.assert_allclose(m[:2], [.5 * np.var(z - t), split(z, t, y)[1]])

    def test_spread_not_covariance(self):
        y = np.array([0, 0, 3, 3])
        z = np.array([1., -1., 0., 0.])
        u = np.array([0., 0., 1., -1.])
        np.testing.assert_allclose(decompose(z / 2, z, u, y), [0, .1875])
        np.testing.assert_allclose(decompose(z, -z, z, y), [1, 0])
