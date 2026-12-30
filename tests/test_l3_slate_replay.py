"""CPU-only contracts for replay on a shared nonlinear toy encoder."""

from itertools import product
import unittest

import torch

from l3_anchor_loss import Controls
from l3_blind_inputs import present
from l3_order_signal import terms
from l3_slate_check import compare, direct, timed
from l3_slate_replay import cut, replay


DOCUMENTS = (b'a', b'b', b'c', b'd', b'e')
BUDGET = (3, 4)
BIAS = torch.tensor([-.5, .125, .75, -.25, 0.], dtype=torch.double)


def view(tape=(False,) * 3, signs=(1, -1), mask=(True, False)):
    return present(b'q', DOCUMENTS, signs, tape, mask)


class Slate(unittest.TestCase):
    def setUp(self):
        self.p = torch.linspace(.2, .9, 8, dtype=torch.double, requires_grad=True)
        self.params = (self.p,)

    def encode(self, role, payload):
        j = (b'q', *DOCUMENTS).index(payload)
        self.assertEqual(role, 'document' if j else 'query')
        t = self.p.roll(j).square()
        # Shared rows, repeated maxima and a masked last bin.
        return torch.stack((t, t, self.p / 3)).amax(0) * t.new_tensor([1] * 7 + [0])

    def test_full_differential(self):
        for tape in product((False, True), repeat=3):
            for mask in product((False, True), repeat=2):
                for arm in Controls._fields:
                    args = view(tape, mask=mask), BIAS, self.encode, self.params, arm, BUDGET
                    compare(direct(*args), replay(*args), 1e-10)
        self.assertIsNone(self.p.grad)

    def test_hidden_and_visible(self):
        def calc(signs):
            return replay(view(signs=signs), BIAS, self.encode, self.params, budgets=BUDGET)
        a = calc((1, 1))
        compare(a, calc((1, -1)), 0)
        self.assertFalse(torch.equal(a.gradients[0], calc((-1, 1)).gradients[0]))

    def test_rounded_ties_and_empty(self):
        x = torch.tensor([1e-11, 2., 1., 1.0001, 0.]).half().float()
        self.assertEqual(cut(x, 2).keys.tolist(), [1, 2])
        self.assertEqual(cut(x, 5).keys.tolist(), [1, 2, 3])
        with self.assertRaises(ValueError):
            cut(torch.zeros(5), 3)
        with self.assertRaises(ValueError):
            cut(torch.tensor([float('nan')]), 1)

    def test_partial_support_and_no_overlap(self):
        def separate(role, payload):
            mask = [int(i < 2) ^ int(role == 'document') for i in range(8)]
            return self.p * self.p.new_tensor(mask)
        args = view(), BIAS, separate, self.params, 'observed', (4, 7)
        a = replay(*args)
        compare(direct(*args), a, 0)
        self.assertEqual([len(x.keys) for x in a.postings], [2, 6, 6, 6, 6, 6])
        self.assertEqual(a.gradients[0].abs().sum(), 0)

    def test_replay_drift_returns_nothing(self):
        self.p.grad = torch.ones_like(self.p)
        for fault in ('key', 'value', 'detached', 'shape', 'version'):
            calls = 0

            def broken(role, payload):
                nonlocal calls
                calls += 1
                x = self.encode(role, payload)
                if calls == 12:
                    if fault == 'key':
                        return x.roll(1)
                    if fault == 'value':
                        return x * 1.01
                    if fault == 'detached':
                        return x.detach()
                    if fault == 'shape':
                        return torch.cat((x, x.new_zeros(1)))
                    with torch.no_grad():
                        self.p.add_(0.)
                return x

            with self.assertRaises((ValueError, RuntimeError)):
                replay(view(), BIAS, broken, self.params, budgets=BUDGET)
            self.assertEqual(calls, 12)
            self.assertTrue(torch.equal(self.p.grad, torch.ones_like(self.p)))

    def test_incorrect_inputs(self):
        for offsets in (BIAS.clone().requires_grad_(), BIAS[:-1], BIAS * float('nan')):
            with self.assertRaises(ValueError):
                replay(view(), offsets, self.encode, self.params, budgets=BUDGET)
        with self.assertRaises(ValueError):
            replay(view()._replace(directions=(1, 2)), BIAS, self.encode, self.params)
        unrelated = torch.ones_like(self.p, requires_grad=True)
        with self.assertRaises(RuntimeError):
            replay(view(), BIAS, self.encode, (unrelated,), budgets=BUDGET)

    def test_live_graphs_and_repeated_document(self):
        def wide(role, payload):
            return self.encode(role, payload).repeat(32)

        a, full = timed(direct, wide, view(), BIAS, self.params)
        b, cache = timed(replay, wide, view(), BIAS, self.params)
        compare(a, b, 1e-10)
        self.assertEqual((full['calls'], full['graphs']), (6, 6))
        self.assertEqual((cache['calls'], cache['graphs']), (12, 1))
        # Repeated document uses across two topics contribute twice.
        w = view()._replace(query=b'a2')

        def enc(role, data):
            return wide(role, b'q' if role == 'query' else data)

        c = replay(w, -BIAS, enc, self.params)
        d = direct(w, -BIAS, enc, self.params)
        torch.testing.assert_close(a.gradients[0] + d.gradients[0], b.gradients[0] + c.gradients[0])

    def test_two_isolated_losses_are_not_the_slate(self):
        s = torch.tensor([[3., -2., 1., -1., .25]], requires_grad=True)
        g = torch.tensor([[3, 2, 3, 2, 0]])
        full = terms(s, g).ordered.sum()
        half = sum(terms(s[:, j], g[:, j]).ordered.sum() / 2
                   for j in ([0, 1, 4], [2, 3, 4]))
        a, = torch.autograd.grad(full, s)
        b, = torch.autograd.grad(half, s)
        self.assertGreater((a - b).abs().max().item(), .01)
