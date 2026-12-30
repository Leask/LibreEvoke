"""Direction information, strength and latent partition are distinct."""

import itertools
import unittest

import torch

from l3_anchor_loss import controls
from l3_order_signal import terms


class Directions(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[3., -2., 1., -1., .25]], dtype=torch.float64, requires_grad=True)

    def loss(self, a, b):
        return controls(self.x, torch.tensor([[a, b]]))

    def close(self, a, b):
        torch.testing.assert_close(a, b, atol=1.e-12, rtol=1.e-12)
        g, = torch.autograd.grad(a.sum(), self.x, retain_graph=True)
        h, = torch.autograd.grad(b.sum(), self.x, retain_graph=True)
        torch.testing.assert_close(g, h, atol=1.e-12, rtol=1.e-12)

    def test_all_observations(self):
        pool = {}
        for a, b in itertools.product((-1, 1), repeat=2):
            labels = [3, 2] if a > 0 else [2, 3]
            labels += [3, 2] if b > 0 else [2, 3]
            pool[a, b] = terms(self.x, torch.tensor([labels + [0]])).ordered
        for a, b in itertools.product((-1, 0, 1), repeat=2):
            got = self.loss(a, b)
            valid = [v for (i, j), v in pool.items() if a in (0, i) and b in (0, j)]
            self.close(got.observed, sum(valid) / len(valid))
            self.close(got.blind, sum(pool.values()) / 4)
            if a * b == 0:
                self.close(got.observed, got.matched)
            else:
                self.close(got.matched, (self.loss(a, 0).observed + self.loss(0, b).observed) / 2)

    def test_walsh_effects_and_gradients(self):
        a, b, c, d = [self.loss(i, j) for i, j in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
        zero = self.x[:, 4:]
        z = torch.logaddexp(self.x[:, :4], zero)
        main = a.matched - a.blind
        self.close(main, (z[:, 1] - z[:, 0] + z[:, 3] - z[:, 2]) / 12)
        self.close(2 * main, (a.observed - d.observed) / 2)
        interaction = (a.observed - b.observed - c.observed + d.observed) / 4
        self.close(a.observed - a.blind, 2 * main + interaction)
        self.assertGreater(abs(float(interaction.detach().item())), 1.e-4)

    def test_orientation_not_revealed_by_position(self):
        rows = torch.tensor(list(itertools.product((-1, 0, 1), repeat=2)))
        x = self.x.expand(len(rows), 5)
        baseline = controls(x, rows)
        for perm, signs in [([1, 0, 2, 3, 4], rows * rows.new_tensor([-1, 1])),
                            ([2, 3, 0, 1, 4], rows.flip(1))]:
            for p, q in zip(baseline, controls(x[:, perm], signs), strict=True):
                self.close(p, q)

    def test_same_gradient_mean_not_same_training(self):
        u = self.loss(1, 0).observed
        v = self.loss(0, 1).observed
        mean = self.loss(1, 1).matched
        self.close((u + v) / 2, mean)
        gradients = [torch.autograd.grad(y.sum(), self.x)[0] for y in (u, v, mean)]
        gu, gv, gm = gradients
        variance = ((gu - gm).square() + (gv - gm).square()).sum() / 2
        self.assertGreater(variance.item(), .001)
        torch.testing.assert_close(variance, (gu - gv).square().sum() / 4)

    def test_errors_and_extreme_logits(self):
        s = torch.tensor([[1, 0]])
        for x in (self.x[:, :4], self.x.repeat(1, 2), self.x * torch.nan):
            with self.assertRaises(ValueError):
                controls(x, s)
        for mask in (s.float(), torch.tensor([[1, 2]]), s[:, :1]):
            with self.assertRaises(ValueError):
                controls(self.x, mask)
        out = controls((self.x * 1000.).half(), s)
        self.assertTrue(torch.isfinite(torch.stack(out)).all())
