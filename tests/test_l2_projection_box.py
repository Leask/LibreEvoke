"""Local activation limits, exact comparisons and admission."""

import unittest

import numpy as np
import torch

from l2_projection import objective as old
from l2_projection_box import activation, clip, match, moved, objective, solve
from l2_projection_probe import decide


class BoxHead(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(8201)
        r = rng.standard_normal
        h, e = r((6, 4, 3)), r((6, 4, 3))
        h /= np.linalg.norm(h, axis=2, keepdims=True)
        e /= np.linalg.norm(e, axis=2, keepdims=True)
        data = (h, e, rng.random((6, 4)), r((6, 2, 5)), np.ones((6, 2)) / 12.,
                r((6, 8, 5)), r((6, 8)), r((6, 8)))
        return tuple(map(torch.from_numpy, data))

    def test_origin_and_grad(self):
        data = self.fixture()
        w = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True)
        a = old('Token', data)(w)
        b = objective('Box', data, w)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a[0], w), torch.autograd.grad(b[0], w))
        self.assertTrue(torch.autograd.gradcheck(lambda v: objective('Box', data, v), (w + .19,)))

    def test_independent_safety(self):
        h, e, weights = [v.numpy() for v in self.fixture()[:3]]
        w = 1.e4 * np.eye(3)
        y, sat = activation(w, h, e, weights)
        self.assertLessEqual(abs(y).max(), .5)
        self.assertGreater(sat, .5)
        np.testing.assert_allclose(((1. + y) * weights).sum(1), weights.sum(1))
        self.assertAlmostEqual(np.linalg.norm(clip(w), 2), .25)

    def test_matching_stationary(self):
        w = np.ones((2, 2))
        x = np.array([[.3, -.3], [.1, -.1]])
        y = np.array([[.2, -.2], [0., 0.]])
        a, b = match(w, x, y)
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(moved(w, a), [.1, 0.])

    def test_cpu_steps(self):
        _, info = solve('Box', self.fixture())
        self.assertTrue(np.isfinite(info['cost']))
        self.assertGreater(info['calls'], 1)

    def test_no_posthoc_selection(self):
        reports = [{'Box': {'human': -.01}}]
        diffs = {k: dict(ndcg=dict(mean=.01, ci=[.001, .02]), recall=dict(ci=[0., .02]))
                 for k in ('Token', 'Hybrid', 'Human', 'Wrong', 'Clip', 'Matched')}
        pairs = {'Box': {'new': 1}}
        self.assertTrue(decide(reports, pairs, diffs)['advance'])
        pairs['Box']['new'] = 0
        self.assertFalse(decide(reports, pairs, diffs)['advance'])


if __name__ == '__main__':
    unittest.main()
