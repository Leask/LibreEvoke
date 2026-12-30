"""Two losses on a learnable full-batch example."""

import unittest

import torch

from l2_full_fit import fit, result
from l2_posting_features import DIM


class FullFitTest(unittest.TestCase):
    def test_descent(self):
        torch.set_num_threads(1)
        w = torch.ones(12, 3)
        z = torch.zeros(12, 3, 772 + DIM)
        z[:, 0, 772] = 1.
        z[:, 1, 772] = -1.
        x = torch.cat([z, w[:, :, None]], dim=2)
        t = dict(x=x, base=w, docs=torch.eye(3)[None].repeat(12, 1, 1), tau=torch.ones(12, 1),
                 frozen=w, lex=torch.zeros_like(w), valid=torch.ones_like(w, dtype=torch.bool))
        delta = torch.tensor([[.2, -.2, .0]]).repeat(12, 1)
        for kind, target in [('KL', delta + w), ('Score', delta)]:
            _, history = fit(t, kind, target, steps=5)
            self.assertLess(history['final'], history['initial'] / 10.)
            self.assertGreaterEqual(history['steps'][-1]['evaluations'], 5)

    def test_control(self):
        t = {k: dict(eliminated=v) for k, v in
             [('Posting', .15), ('Atom', .0), ('Displaced', .05), ('Identity', .14)]}
        status = result('Score', t, dict(Posting=dict(used=dict(slope=.7, saturated=0.))))
        self.assertTrue(status['healthy'] and status['fit_signal'])
        self.assertFalse(status['geometry'])
