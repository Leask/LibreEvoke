"""Counterfactual support/amplitude decomposition on CPU toys."""

import unittest

import numpy as np
import torch

from l2_partner import ViewHead, top
from l2_partner_cross import analyze, classify, crossed, decompose


class CrossTest(unittest.TestCase):
    def test_forward(self):
        model = ViewHead()
        base = torch.ones(2, 128)
        token = torch.zeros_like(base, dtype=torch.long)
        token[:, 64] = 1
        states = torch.zeros(2, 768)
        states[1, 0] = 1.
        df = torch.ones_like(token)
        df[1, 64] = 2
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.net[0].weight[0, 0] = 1.
            model.net[-1].weight[0, 0] = 1.
        data = dict(base=base, keep=top(base), states=states, token=token,
                    df=df, features=torch.zeros(2, 128, 4))
        x = crossed(model, data, torch.arange(2))
        torch.testing.assert_close(x.sum(2), torch.full((2, 4), 64.))
        torch.testing.assert_close(x[1, 0], x[1, 2])
        torch.testing.assert_close(x[1, 1], x[1, 3])
        self.assertEqual(x[0, 0, 64].item(), 0.)
        self.assertEqual(x[0, 2, 64].item(), 1.)
        self.assertGreater(x[0, 3, 64].item(), 1.)

    def test_decomposition(self):
        r = decompose(dict(A=1., B=.75, C=.5, D=0.))
        self.assertEqual(r['interaction'], -.25)
        self.assertEqual(r['support'], -.625)
        self.assertEqual(r['amplitude'], -.375)
        self.assertEqual(r['diff'], -.25)

    def test_strata(self):
        roles = dict(paired=4, groups=[1, 1, 2, 2, 3, 4, 5, 6],
                     sources=['fever'] * 2 + ['nq'] * 2 + ['fever', 'nq', 'hotpotqa', 'hotpotqa'])
        a = np.ones((8, 2))
        b = a.copy()
        b[[0, 4, 5], :] = .5
        r = analyze(roles, dict(A=a, B=b, C=a, D=b))
        self.assertAlmostEqual(r['pairs']['total']['mean'][0], -.125)
        self.assertAlmostEqual(r['ordinary']['total']['mean'][0], -1 / 3)
        self.assertEqual(classify(r['ordinary']), 'amplitude')
        self.assertEqual(classify(analyze(roles, dict(A=a, B=a, C=b, D=b))['ordinary']), 'support')
        self.assertEqual(classify(analyze(roles, dict(A=a, B=a, C=a, D=b))['ordinary']), 'unresolved')
