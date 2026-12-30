"""Operator, numerical derivative, gap and promotion tests."""

import unittest

import numpy as np
import torch
from torch.nn.functional import normalize

from l2_winner import ARMS, RADIUS, assess, condition, emit, problem, solve


class WinnerTest(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(71)
        self.h, self.e = [normalize(torch.randn(2, 4, 3, generator=gen, dtype=torch.float64), dim=2)
                          for _ in range(2)]
        self.w = torch.tensor([[1., 3., 2., 0.], [2., 9., 0., 0.]], dtype=torch.float64)
        self.mask = self.w > 0
        docs = torch.randn(5, 4, generator=gen, dtype=torch.float64)
        self.loss, self.count = problem(np.array([3, 2]), np.array([3, 1, 1, 0, 3]),
                                        docs, torch.zeros(5, dtype=docs.dtype), 2.)

    def test_linear_center(self):
        m = torch.eye(3, dtype=self.w.dtype) * RADIUS / 2.
        x = emit(self.w, self.h, self.e, m)
        y = emit(self.w, self.h, self.e, -m)
        torch.testing.assert_close(x + y, 2. * self.w)
        torch.testing.assert_close(x.sum(1), self.w.sum(1))
        self.assertTrue(torch.equal(x > 0, self.mask))
        self.assertTrue(((x >= .75 * self.w) & (x <= 1.25 * self.w)).all())

    def test_controls(self):
        order = torch.tensor([[2, 1, 0, 3], [1, 0, 2, 3]])
        args = self.h, self.mask, order
        for arm in ('Static', 'Context'):
            z = condition(arm, *args)
            torch.testing.assert_close(z[:, 0], z[:, 1])
        torch.testing.assert_close(condition('Shuffle', *args)[1, 0], self.h[1, 1])
        for arm in ('Reverse', 'Winner'):
            torch.testing.assert_close(condition(arm, *args), self.h)

    def test_pair_derivative(self):
        self.assertEqual(self.count, 3)
        zero = torch.zeros(3, 3, dtype=self.w.dtype, requires_grad=True)
        for reverse in (False, True):
            def f(x):
                return self.loss(emit(self.w, self.h, self.e, x), reverse)

            self.assertTrue(torch.autograd.gradcheck(f, (zero,)))
            m, log = solve(self.w, self.h, self.e, self.loss, reverse)
            self.assertAlmostEqual(log[-1][0], f(m).item())
            self.assertLess(log[-1][0], log[0][0])
            self.assertLessEqual(m.norm(), RADIUS + 1.e-9)
            self.assertGreaterEqual(log[-1][1], -1.e-10)

    def test_no_fit_rescue(self):
        scores = {k: np.zeros((3, 11)) for k in (*ARMS, 'zero', 'Weight')}
        fit = {k: dict(strict=.8 + .01 * (k == 'Winner')) for k in scores}
        self.assertFalse(assess(scores, fit)['advance'])
        scores['Winner'][1] = .003
        self.assertTrue(assess(scores, fit)['advance'])
        scores['Winner'][0] = -.003
        self.assertFalse(assess(scores, fit)['advance'])
