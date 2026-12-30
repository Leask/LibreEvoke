import itertools
import math
import unittest

import torch

from l3_order_signal import terms


def full_order(scores, grades):
    """Independent small-list reference: enumerate full permutations."""
    useful = [i for i, g in enumerate(grades) if g > 1]
    zeros = [i for i, g in enumerate(grades) if g == 0]
    w = [math.exp(t) for t in scores]
    total = []
    for a, b in itertools.combinations(useful, 2):
        ab = ba = 0.
        for perm in itertools.permutations([a, b, *zeros]):
            prob = math.prod(w[i] / sum(w[j] for j in perm[k:]) for k, i in enumerate(perm))
            if perm[:2] == (a, b):
                ab += prob
            if perm[:2] == (b, a):
                ba += prob
        c = -math.log(ab + ba)
        if grades[a] == grades[b]:
            total.append((c, c, c))
        else:
            total.append((c, -.5 * math.log(ab * ba), -math.log(ab if grades[a] > grades[b] else ba)))
    return [sum(col) / len(total) for col in zip(*total)]


class OrderTest(unittest.TestCase):
    def test_exhaustive(self):
        rng = torch.Generator().manual_seed(30113)
        for k in (1, 2, 3, 4):
            g = torch.tensor([[3, 2, 3, 1, -1] + [0] * k, [2, 3, 2, 2, 1] + [0] * k])
            x = torch.randn(g.shape, dtype=torch.double, generator=rng)
            expected = [full_order(a, b) for a, b in zip(x.tolist(), g.tolist(), strict=True)]
            torch.testing.assert_close(torch.stack(terms(x, g), 1), torch.tensor(expected, dtype=x.dtype),
                                       rtol=1e-12, atol=1e-12)

    def test_orientation_only(self):
        x = torch.tensor([[.2, 1., -.7, .4, -1., 13., 8.]], dtype=torch.double, requires_grad=True)
        g = torch.tensor([[3, 2, 2, 0, 0, -1, 1]])
        c, s, f = terms(x, g)
        z = x[0, 3:5].logsumexp(0)
        h = torch.logaddexp(x[0, :3], z)
        expected = (h[1] + h[2] - 2 * h[0]) / 6
        torch.testing.assert_close(f - s, expected.reshape(1), rtol=1e-12, atol=1e-12)
        for t in (c, s, f):
            grad = torch.autograd.grad(t, x, retain_graph=True)[0][0]
            self.assertEqual(grad[5:].abs().sum().item(), 0.)
            self.assertAlmostEqual(grad.sum().item(), 0.)
        flip = g.clone()
        flip[g == 3], flip[g == 2] = 2, 3
        u, v, w = terms(x, flip)
        torch.testing.assert_close((u, v, f + w), (c, s, 2 * s))

    def test_attenuation(self):
        for m in (1, 2, 9, 31):
            x = torch.zeros(1, 2 + m, dtype=torch.double, requires_grad=True)
            g = torch.tensor([[3, 2] + [0] * m])
            _, s, f = terms(x, g)
            diff = torch.autograd.grad(f - s, x)[0][0]
            self.assertAlmostEqual(diff[0].item(), -.5 / (1 + m))
            self.assertAlmostEqual(diff[1].item(), .5 / (1 + m))
            self.assertAlmostEqual(diff[2:].abs().sum().item(), 0.)

    def test_gradient_and_permutation(self):
        x = torch.tensor([[.2, -.1, .7, -.4, .9]], dtype=torch.double, requires_grad=True)
        g = torch.tensor([[2, 3, 0, 3, 0]])
        self.assertTrue(torch.autograd.gradcheck(lambda t: tuple(terms(t, g)), x))
        k = [3, 2, 0, 4, 1]
        torch.testing.assert_close(terms(x, g), terms(x[:, k] + 127, g[:, k]))

    def test_no_forced_order(self):
        g = torch.tensor([[2, 2, 0], [3, 3, 0]])
        x = torch.tensor([[4., -1., .7], [-.4, .8, .9]], dtype=torch.double)
        c, s, f = terms(x, g)
        self.assertTrue(torch.equal(c, s) and torch.equal(s, f))
        self.assertTrue(torch.equal(terms(x[:1], g[:1]).ordered, f[:1]))

    def test_precision_and_masked_padding(self):
        x = torch.tensor([[900., -900., 0., 65504.]], dtype=torch.float16, requires_grad=True)
        v = torch.stack(terms(x, torch.tensor([[2, 3, 0, -1]])))
        self.assertEqual(v.dtype, torch.float32)
        self.assertTrue(torch.isfinite(torch.autograd.grad(v.sum(), x)[0]).all())
        g = torch.tensor([[3, 2, 0, 0]])
        torch.testing.assert_close(terms(torch.zeros_like(g).float(), g),
                                   terms(torch.full_like(g, 1e8, dtype=torch.float32), g))

    def test_bad_input(self):
        for values in ([2, 1, 0], [2, 3, -1], [2, 4, 0], [2., 3., 0.]):
            with self.assertRaises(ValueError):
                terms(torch.zeros(1, 3), torch.tensor([values]))
        g = torch.tensor([[3, 2, 0]])
        for x in (torch.ones(3), torch.ones(1, 4), g, torch.tensor([[float('nan'), 0., 0.]])):
            with self.assertRaises(ValueError):
                terms(x, g)
