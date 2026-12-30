"""Fixed-support projection and decision tests, no model or device needed."""

import unittest

import numpy as np
import torch

from l2_projector import ARMS, check_primal, cycle, judge, project, store


class ProjectorTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[[1., 1., 0.], [2., 2., 0.]],
                               [[0., 0., 0.], [0., 0., 0.]]], dtype=torch.double)
        self.r = torch.tensor([[1., 2.], [2., 3.]], dtype=torch.double)
        self.perm = torch.as_tensor(cycle(2, 22601))

    def test_unobserved_and_collinear(self):
        a, visible, e, g = project(self.x, self.r, self.perm)
        self.assertEqual(visible.sum(), 2)
        self.assertLess(max(e, g), 1.e-12)
        self.assertTrue((a[1] == 0.).all())
        self.assertTrue((a[0, 2] == 0.).all())
        self.assertAlmostEqual(a[0, 1, 0].item(), 1. / 3.)
        for i in range(2):
            check_primal(self.x[i], self.r[i], a[i, :, 0])

    def test_batch_vs_single(self):
        gen = torch.Generator().manual_seed(1)
        x = torch.rand(4, 7, 5, dtype=torch.double, generator=gen)
        r = torch.rand(4, 7, dtype=torch.double, generator=gen)
        p = torch.as_tensor(cycle(7, 22602))
        batch = project(x, r, p)[0]
        for i in range(len(x)):
            single = project(x[i:i + 1], r[i:i + 1], p)[0]
            self.assertTrue(torch.allclose(batch[i], single[0]))
            check_primal(x[i], r[i, p], batch[i, :, 2])

    def test_floor_clip_and_padding(self):
        x = torch.tensor([[0., 2. ** -24, .25, .5]], dtype=torch.double)
        a = torch.tensor([[[1.], [-3.], [-1.], [3.]]], dtype=torch.double)
        self.assertEqual(store(x, a).flatten().tolist(), [0., 2. ** -24, .125, .75])

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            project(self.x, self.r, torch.arange(2))
        with self.assertRaises(ValueError):
            store(-self.r, self.x)
        self.r[0, 0] = np.nan
        with self.assertRaises(ValueError):
            project(self.x, self.r, self.perm)

    def test_one_direction_is_not_enough(self):
        rows = {f: {k: {metric: np.ones(4) for metric in ('known', 'ndcg', 'mse', 'strict')}
                    for k in ('zero', *ARMS)} for f in 'AB'}
        costs = {f: {k: 1 for k in rows[f]} for f in rows}
        for f in 'AB':
            rows[f]['Aligned']['mse'] -= .1
            rows[f]['Aligned']['ndcg'] += .02
        self.assertTrue(judge(rows, costs)['advance'])
        rows['A']['Prior']['mse'] -= .2
        self.assertFalse(judge(rows, costs)['checks']['mse'])
