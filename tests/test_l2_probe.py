"""L2.2b gradient and grade-mask tests, no model or data files."""

import unittest

import torch
from torch import nn

from l2_probe import Residual, derivatives, objectives


class ProbeTest(unittest.TestCase):
    def test_only_strict(self):
        z = torch.tensor([0., 0.], requires_grad=True)
        result = objectives(z, torch.tensor([2, 1]), torch.ones(2))
        self.assertEqual(set(result), {'human'})
        result['human'].backward()
        self.assertEqual(z.grad.tolist(), [-.5, .5])

    def test_only_ties(self):
        z = torch.zeros(3, requires_grad=True)
        t = torch.tensor([3., 1., 0.], requires_grad=True)
        result = objectives(z, torch.ones(3), t)
        self.assertEqual(set(result), {'within'})
        result['within'].backward()
        self.assertIsNone(t.grad)
        self.assertLess(z.grad[0].item(), 0.)
        self.assertAlmostEqual(z.grad.sum().item(), 0., places=6)

    def test_group_translation(self):
        y = torch.tensor([3, 3, 1, 1])
        x = torch.tensor([.2, .5, 1., 2.])
        a = objectives(x, y, -x)
        b = objectives(x + y.float(), y, -x - y.float())
        self.assertAlmostEqual(a['within'].item(), b['within'].item(), places=6)
        self.assertLess(b['human'].item(), a['human'].item())

    def test_chain_rule(self):
        layer = nn.Linear(3, 2, bias=False)
        block = Residual(layer, 2)
        x = torch.eye(3)
        ref = layer(x)
        layer.requires_grad_(False)
        layer.register_forward_hook(block)
        self.assertTrue(torch.equal(layer(x), ref))
        q, docs = layer(x[:1]), layer(x[1:])
        params = [block.up.weight, block.down.weight]
        loss = (q @ docs.T).sum()
        result = derivatives(q, docs, loss, params)
        full, down = torch.autograd.grad(loss, params)
        torch.testing.assert_close(result['q_backbone'] + result['d_backbone'],
                                   full.flatten().double(), rtol=1.e-5, atol=1.e-7)
        self.assertEqual(down.count_nonzero().item(), 0)


if __name__ == '__main__':
    unittest.main()
