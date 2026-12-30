import itertools
import unittest

import torch

from l3_direction_mass import weights
from l3_order_signal import terms


class IdentityTest(unittest.TestCase):
    def test_value_and_gradient(self):
        rows = [[0] * z + [2] * a + [3] * b + [1]
                for z, a, b in itertools.product((1, 2, 8, 21), (1, 2, 5), (1, 3, 6))]
        width = max(map(len, rows))
        grades = torch.tensor([r + [-1] * (width - len(r)) for r in rows])
        expected = torch.tensor([weights(r) for r in rows], dtype=torch.double)
        rng = torch.Generator().manual_seed(31016)
        for scale in (0., 1., 100.):
            x = (torch.randn(grades.shape, dtype=torch.double, generator=rng) * scale).requires_grad_()
            _, symmetric, directed = terms(x, grades)
            z = x.masked_fill(grades != 0, -torch.inf).logsumexp(1, keepdim=True)
            u = torch.logaddexp(x, z)

            def mean(g):
                return u.masked_fill(grades != g, 0.).sum(1) / (grades == g).sum(1)

            diff = directed - symmetric
            closed = expected[:, 2] * .5 * (mean(2) - mean(3))
            grad, = torch.autograd.grad(diff.sum(), x)
            ref, = torch.autograd.grad(closed.sum(), x)
            for observed, reference in [(diff, closed), (grad, ref)]:
                torch.testing.assert_close(observed, reference, atol=1e-12, rtol=1e-12)
            if not scale:
                torch.testing.assert_close(grad.abs().sum(1), expected[:, 3], atol=1e-12, rtol=1e-12)
