"""Numerical checks for the balanced exposure controls. No task data."""

import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != 'torch':
        raise
    raise unittest.SkipTest('research probe requires torch') from error

from l3_context_loss import block, contexts


def metadata(n):
    return (torch.arange(6 * n).reshape(n, 6),
            torch.tensor([[3, 3, 2, 2, 3, 2]]).repeat(n, 1))


class Balanced(unittest.TestCase):
    def close(self, x, y):
        torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-12)

    def test_gradient_and_permutation(self):
        rng = torch.Generator().manual_seed(33012)
        q = torch.randn(32, 1, 7, dtype=torch.double, generator=rng, requires_grad=True)
        d = torch.randn(32, 4, 7, dtype=torch.double, generator=rng, requires_grad=True)
        lex = torch.randn(32, 4, dtype=torch.double, generator=rng)
        score = (q * d).sum(-1) + lex
        f, s, contrast = contexts(score, *metadata(32))

        def check(x, y):
            self.close(x, y)
            for z in (q, d):
                gx, = torch.autograd.grad(x.sum(), z, retain_graph=True)
                gy, = torch.autograd.grad(y.sum(), z, retain_graph=True)
                self.close(gx, gy)

        for signal in (f, s, contrast):
            for arm in signal[1:]:
                check(arm.mean(1), signal.all_pairs)
        for left, right, expected in zip(f, s, contrast, strict=True):
            check(left - right, expected)
        check(contrast.matching[:, 0], contrast.matching[:, 1])
        check(contrast.all_pairs, (score[:, 2:].mean(1) - score[:, :2].mean(1)) / 2)
        ids, grades = metadata(32)
        order = [1, 0, 2, 3]
        reversed_f, _, _ = contexts(score[:, order], ids[:, order + [4, 5]], grades)
        check(reversed_f.matching, f.matching.flip(1))

    def test_same_direction_different_loss(self):
        r = torch.tensor([[3., -2., 1., -1.]], dtype=torch.double, requires_grad=True)
        f, s, delta = contexts(r, *metadata(1))
        self.assertGreater(abs((f.matching[0, 0] - f.matching[0, 1]).item()), .5)
        self.close(f.matching - s.matching, delta.matching)
        self.close(delta.matching[:, 0], delta.matching[:, 1])
        # Changing confidence per comparison breaks the balanced identity.
        weights = torch.ones((1, 2, 2))
        weights[0, 0, 0] = 1.5
        weights[0, 1, 1] = .5
        weighted = block(weights * delta.cells.reshape(-1, 2, 2))
        self.assertNotEqual(weighted.matching[0, 0].item(), weighted.matching[0, 1].item())

    def test_common_competitor(self):
        scores = torch.tensor([[0., 3., .5, 1., -2., -4.]], dtype=torch.double, requires_grad=True)
        z = scores[:, 4:].logsumexp(1, keepdim=True)
        x = torch.logaddexp(torch.zeros_like(z), scores[:, :4] - z)
        _, _, delta = contexts(x, *metadata(1))
        self.close(delta.matching[:, 0], delta.matching[:, 1])
        grads = [torch.autograd.grad(v.sum(), scores, retain_graph=True)[0]
                 for v in delta.matching.unbind(1)]
        self.close(*grads)
        self.assertTrue((grads[0][:, 4:] != 0).all())

    def test_invalid_and_tied(self):
        ids, g = metadata(1)
        zeros = torch.zeros(1, 4)
        _, _, delta = contexts(zeros, ids, g)
        self.assertTrue((delta.cells == 0).all())
        for x, a, b in [(torch.zeros(1, 6), ids, g), (zeros + torch.nan, ids, g),
                        (zeros, ids % 5, g), (zeros, ids, 3 - g)]:
            with self.assertRaises(ValueError):
                contexts(x, a, b)
