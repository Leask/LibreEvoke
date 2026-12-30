"""Synthetic L2.2 identity, gradient and budget tests."""

import unittest

import torch

from l2_pool import pool


class PoolTest(unittest.TestCase):
    def setUp(self):
        self.logits = torch.tensor([[.6, .5, .3, .1],
                                    [.7, .1, .8, .2],
                                    [.1, .5, .3, .6]])
        self.opts = dict(owners=torch.tensor([0, 0, 1]), gate=torch.ones(4),
                         rows=2, token_k=2, budget=2)

    def test_exact_reference(self):
        x, ids, n = pool(self.logits, **self.opts)
        expected = torch.tensor([[.7, 0., .8, 0.], [0., .5, 0., .6]])
        self.assertTrue(torch.equal(x, expected.half().float()))
        self.assertEqual(n.item(), 0)
        y, _, n = pool(self.logits, fixed=ids, **self.opts)
        self.assertTrue(torch.equal(x, y))
        self.assertEqual(n.item(), 0)

    def test_support_turnover(self):
        x, ids, _ = pool(self.logits, **self.opts)
        changed = self.logits.clone()
        changed[0, 3] = 2.
        y, _, _ = pool(changed, fixed=ids, **self.opts)
        z, _, _ = pool(changed, **self.opts)
        self.assertTrue(torch.equal(x, y))
        self.assertEqual(z[0, 3].item(), 2.)
        self.assertTrue(torch.all((z > 0).sum(1) == 2))

    def test_padding_and_underflow(self):
        logits = torch.tensor([[1., -2., -3., -4.], [1., -2., -3., -4.]])
        opts = dict(self.opts, owners=torch.tensor([0, 1]))
        x, ids, _ = pool(logits, **opts)
        y, _, n = pool(-logits, fixed=ids, **opts)
        self.assertTrue(torch.equal(x > 0, y > 0))
        self.assertEqual(n.item(), 2)
        self.assertEqual(y[0, 0].half().item(), 2. ** -24)

    def test_tied_budget(self):
        opts = dict(self.opts, token_k=4, budget=1)
        x, _, _ = pool(torch.ones_like(self.logits), **opts)
        self.assertTrue(torch.equal(x[:, 0], torch.ones(2)))

    def test_gradients_on_both_sides(self):
        _, ids, _ = pool(self.logits, **self.opts)
        for anchor in (ids, None):
            q, d = [self.logits.clone().requires_grad_() for _ in range(2)]
            a, _, _ = pool(q, fixed=anchor, **self.opts)
            b, _, _ = pool(d, fixed=anchor, **self.opts)
            (a[0] @ (b[0] - b[1])).backward()
            for v in (q, d):
                self.assertGreater(v.grad.norm().item(), 0.)
                self.assertTrue(torch.isfinite(v.grad).all())

    def test_bad_layout(self):
        _, ids, _ = pool(self.logits, **self.opts)
        with self.assertRaises(ValueError):
            pool(self.logits, fixed=ids,
                 **dict(self.opts, owners=torch.tensor([0, 1, 1])))
        with self.assertRaises(ValueError):
            pool(self.logits, **dict(self.opts, owners=torch.tensor([0, 0, 0])))


if __name__ == '__main__':
    unittest.main()
