"""Synthetic identities, tie rules, loss gradients, and posting dot alignment."""

import unittest

import numpy as np
import torch

from l2_intent import KEYS, contrasts, decide, evaluate, objective, orientation, outcomes


class IntentTests(unittest.TestCase):
    def test_weak_is_actual_worst(self):
        m = torch.tensor([[1., -1.], [0., 0.]], requires_grad=True)
        loss = objective(m, 'Weak')
        loss.backward()
        self.assertTrue(torch.equal(m.grad[1], torch.tensor([-.125, -.125])))
        self.assertEqual(m.grad[0, 0].item(), 0.)
        self.assertLess(m.grad[0, 1].item(), 0.)
        self.assertEqual(loss, objective(m, 'Sham'))
        self.assertGreater(loss, objective(m, 'Side'))
        self.assertGreater(objective(m, 'Side'), objective(m, 'Bind'))
        self.assertEqual(objective(m, 'Bind'), objective(m + torch.tensor([8., -8.]), 'Bind'))

    def test_private(self):
        g = {(0, 2): 'E', (0, 3): 'S', (1, 2): 'I', (1, 3): 'C'}
        g.update({(i // 4, i + 4): 'EI'[i % 2] for i in range(8)})
        row = list(range(12))
        self.assertEqual(orientation(row, g), [1, -1, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            orientation(row, {**g, (1, 4): 'E'})
        with self.assertRaises(ValueError):
            orientation(row, {**g, (1, 2): 'E'})
        with self.assertRaises(ValueError):
            orientation(row, {**g, (0, 2): 'S'})

    def test_pairing(self):
        q = torch.arange(18, dtype=torch.float64).reshape(6, 3)
        for private in (False, True):
            docs = torch.arange((72 if private else 18), dtype=q.dtype).reshape(-1, 3)
            scores = contrasts(q, docs, private)
            for i in range(3):
                for j in range(4 if private else 2):
                    k = 8 * i + 2 * j if private else 2 * i
                    left = q[2 * i + (j // 2 if private else j)]
                    self.assertTrue(torch.equal(scores[i, j], docs[k:k + 2] @ left))

    def test_exact(self):
        data = np.ones((5, 6))
        data[:, :2] = [[2, 1], [1, -2], [0, 1], [-1, 0], [-2, -1]]
        r = outcomes(data)
        np.testing.assert_array_equal(r['net'], [1, 0, 0, 0, -1])
        np.testing.assert_array_equal(r['weak'], r['binding'] - r['bias'])
        np.testing.assert_array_equal(r['side'], [1., .5, .75, .25, 0.])
        with self.assertRaises(ValueError):
            outcomes(data[:, :5])

    def test_gates(self):
        rows = {k: np.ones((16, 6)) for k in KEYS}
        for k in KEYS:
            if k != 'Weak':
                rows[k][:, 0] = -1
        table = evaluate(rows)
        self.assertTrue(all(decide(dict(jp=table, es=table)).values()))
        rows['Weak'][:, 4] = -1
        self.assertFalse(decide(dict(jp=table, es=evaluate(rows)))['retention'])
