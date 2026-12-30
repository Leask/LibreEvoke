import unittest

import torch

from l3_direction_response import response
from l3_order_signal import terms


class ResponseTest(unittest.TestCase):
    def test_exact_all_and_useful(self):
        rng = torch.Generator().manual_seed(31017)
        g = torch.randint(-1, 4, (160, 24), generator=rng)
        g[:, :3] = torch.tensor([0, 2, 3])
        for scale in (0., 1., 100.):
            x = (scale * torch.randn(g.shape, generator=rng, dtype=torch.double)).requires_grad_()
            result = response(x, g)
            _, s, f = terms(x, g)
            grad, = torch.autograd.grad((f - s).sum(), x)
            direct, = torch.autograd.grad(result.delta.sum(), x)
            useful = grad.masked_fill(g < 2, 0.).abs().sum(1)
            for a, b in [(result.delta, f - s), (direct, grad), (useful, result.useful),
                         (grad.abs().sum(1), result.total)]:
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
            self.assertTrue((result.useful <= result.total).all())
            self.assertTrue((result.total <= result.fraction).all())

    def test_zero_mass_can_completely_dominate_or_disappear(self):
        g = torch.tensor([[3, 2, 0, 1, -1]] * 3)
        x = torch.tensor([[1., -1., z, 1e5, 1e4] for z in (-1000., 0., 1000.)])
        result = response(x, g)
        torch.testing.assert_close(result.useful, x.new_tensor([1., .5, 0.]).double())
        self.assertGreater(result.total[1], result.useful[1])
        self.assertEqual(result.total[2], 0.)

    def test_paired_shams_cancel_before_not_after_independent_steps(self):
        g = torch.tensor([[2, 3, 0], [2, 3, 0], [3, 2, 0]])
        mask = torch.tensor([True, True, False])[:, None]
        a = torch.where(mask & (g > 1), 5 - g, g)
        b = torch.where(~mask & (g > 1), 5 - g, g)
        features = torch.tensor([[2., 1., 0.], [1., -3., 0.], [.5, .1, .2]], dtype=torch.double)

        def loss(theta, labels):
            return terms(features * theta, labels).ordered.mean()

        def grad(theta, labels):
            return torch.autograd.grad(loss(theta, labels), theta)[0]

        t = torch.tensor(.7, dtype=torch.double, requires_grad=True)
        central = terms(features * t, g).symmetric.mean()
        torch.testing.assert_close((loss(t, a) + loss(t, b)) / 2, central)
        mid, = torch.autograd.grad(central, t)
        torch.testing.assert_close((grad(t, a) + grad(t, b)) / 2, mid)
        # After one separate update per arm the next gradient need not cancel.
        actual = (grad(t - .2 * grad(t, a), a) + grad(t - .2 * grad(t, b), b)) / 2
        center = t - .2 * mid
        ref, = torch.autograd.grad(terms(features * center, g).symmetric.mean(), center)
        self.assertGreater(abs(actual - ref).item(), 1e-6)

    def test_missing_direction(self):
        for g in ([0, 2, 2], [2, 2, 3], [0, 3, 4]):
            with self.assertRaises(ValueError):
                response(torch.ones((1, 3)), torch.tensor([g]))
        with self.assertRaises(ValueError):
            response(torch.tensor([[1., float('nan'), 1.]]), torch.tensor([[0, 2, 3]]))
