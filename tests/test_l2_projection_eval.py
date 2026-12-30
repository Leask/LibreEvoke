"""Spectral residuals use held-fold matrices and require all controls."""

import unittest

import numpy as np

from l2_projection_eval import REFS, movement, qualify


class TestTransfer(unittest.TestCase):
    def test_fold_and_mass(self):
        v = np.array([[[1., 0.], [1., 0.]]])
        e = np.array([[[1., 0.], [0., 1.]]])
        view = np.repeat(v, 5, 0), np.repeat(e, 5, 0)
        raw = {'Token_' + str(i): np.eye(2) * i / 20. for i in range(5)}
        fold = np.arange(4, -1, -1)
        weights = np.tile([1., 3.], (5, 1))
        delta = movement('Token', {'Token': view}, fold, weights, raw)
        np.testing.assert_allclose(delta[:, 0], fold * .75 / 20.)
        np.testing.assert_allclose(delta[:, 1], -fold * .25 / 20.)

    def test_control_gate(self):
        stats = {k: dict(ndcg=dict(mean=.006, ci=[.003, .009]), recall=dict(ci=[-.002, .003])) for k in REFS}
        self.assertTrue(qualify(stats)['advance'])
        stats['Mean']['ndcg']['mean'] = .001
        self.assertFalse(qualify(stats)['advance'])


if __name__ == '__main__':
    unittest.main()
