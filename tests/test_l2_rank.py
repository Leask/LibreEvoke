import unittest

import numpy as np
import torch

from l2_rank import assess, CELLS, Direct, project, spectrum


class Rank(unittest.TestCase):
    def test_known_spectrum(self):
        g = np.diag(np.arange(6, 0, -1, dtype=float))
        for mode, keep in [('R4', 4), ('Free', 6)]:
            x, e = project(g, .2, mode)
            part = g.copy()
            part[keep:] = 0
            np.testing.assert_allclose(x, -.2 * part / np.linalg.norm(part))
            self.assertAlmostEqual(e, (part ** 2).sum() / (g ** 2).sum())
            self.assertAlmostEqual(spectrum(x, .2, mode)['norm'], .2)

    def test_bad_input(self):
        x, e = project(np.zeros((2, 4)), 1, 'Free')
        self.assertEqual(e, 0)
        self.assertFalse(x.any())
        with self.assertRaises(ValueError):
            project(np.array([[np.nan]]), .1, 'R4')
        with self.assertRaises(ValueError):
            spectrum(np.eye(6), np.sqrt(6), 'R4')

    def test_gradients(self):
        layer = torch.nn.Linear(6, 5, bias=False)
        layer.requires_grad_(False)
        x = torch.randn((3, 4, 6))
        start = layer(x)
        block = Direct(layer)
        layer.register_forward_hook(block)
        z = layer(x)
        self.assertTrue(torch.equal(start, z))
        z.sum().backward()
        torch.testing.assert_close(block.matrix.grad, x.sum((0, 1)).expand((5, 6)))
        self.assertIsNone(layer.weight.grad)

    def test_paired_effect(self):
        y = np.tile([0, 0, 3], 10)
        sizes = np.full(10, 3)
        target = [np.array([0., 1., 2.])] * 10
        predictions = {k: np.tile([.5, .5, 2.], 10) for k in ('zero', *CELLS)}
        self.assertFalse(assess(predictions, target, y, sizes)['advance'])
        predictions['FreeOrder'] = np.concatenate(target)
        result = assess(predictions, target, y, sizes)
        self.assertTrue(result['advance'])
        self.assertTrue(result['bottleneck'])
        predictions['R4Order'] = np.concatenate(target)
        result = assess(predictions, target, y, sizes)
        self.assertTrue(result['advance'])
        self.assertFalse(result['bottleneck'])
