import math
import unittest

import numpy as np
from scipy import sparse
import torch

from l3_action_risk import judged_table, log_policy, risk
from l3_query_actions import menu, replay


class RiskTest(unittest.TestCase):
    def test_exact_gradient(self):
        z = torch.tensor([.4, -.7, 1.2, .1], dtype=torch.double, requires_grad=True)
        h = torch.tensor(-.1, dtype=torch.double, requires_grad=True)
        losses = torch.tensor([1., .2, 1., .9, 2.], dtype=torch.double)
        for args in ((z,), (z, h)):
            def objective(*inputs):
                return risk(log_policy(*inputs), losses).expected_change

            self.assertTrue(torch.autograd.gradcheck(objective, args))
            logp = log_policy(*args)
            probs = logp.exp().detach()
            result = risk(logp, losses)
            grad = torch.autograd.grad(result.expected_change, args)
            expected = probs @ losses
            torch.testing.assert_close(result.expected_change, expected - losses[0])
            if len(args) == 1:
                torch.testing.assert_close(grad[0], probs[1:] * (losses[1:] - expected))
            else:
                moved = z.detach().softmax(0) @ losses[1:]
                torch.testing.assert_close(grad[0], probs[1:] * (losses[1:] - moved))
                torch.testing.assert_close(grad[1], probs[0] * (1 - probs[0]) * (moved - losses[0]))

    def test_multiplicity(self):
        for n in (1, 8, 64, 848):
            common = torch.tensor(0., requires_grad=True, dtype=torch.double)
            delta = torch.cat((torch.zeros(1), torch.ones(n)))
            free = risk(log_policy(common.expand(n)), delta)
            gated = risk(log_policy(torch.zeros(n), common), delta)
            self.assertAlmostEqual(free.keep_probability.item(), 1 / (1 + n))
            self.assertEqual(free.chosen_change.item(), 0.)
            for evaluated, slope in [(free, n / (n + 1)**2), (gated, .25)]:
                value, = torch.autograd.grad(evaluated.expected_change, common)
                self.assertAlmostEqual(value.item(), slope)

    def test_expected_gain_can_hide_map_harm(self):
        # The +1 harm has the largest probability; the two wins
        # together are more probable. Signs are losses relative to stay.
        p = torch.tensor([.12, .32, .28, .28], dtype=torch.double)
        option = (p[1:] / p[0]).log()
        change = risk(log_policy(option), torch.tensor([2., 3., 1., 1.]))
        self.assertAlmostEqual(change.expected_change.item(), -.24)
        self.assertEqual(change.chosen_change.item(), 1.)
        many = torch.zeros(848)
        logp = log_policy(many, torch.tensor(math.log(99.)))
        self.assertAlmostEqual(logp[0].exp().item(), .01)
        self.assertEqual(logp.argmax().item(), 0)

    def test_gradient_through_choice_not_documents(self):
        # The two-key choice is the only one that elevates the grade-3
        # document above the grade-2 document. One insertion alone is illegal.
        p = np.zeros((5, 24))
        p[0, 8:10] = .01
        p[1, 10:13] = .01
        p[2:4, 0] = 1.
        p[2, 13:16] = .01
        p[4, 1:3] = [1.5, .4]
        opts = menu([0, 1, 2, 3], [1., 1., .5, .5], (p[:4] > 0).sum(1), cap=2)
        results = list(replay(opts, {4: 1.}, sparse.csr_matrix(p), [0, 1, 2], [3, 2, 0]))
        losses = judged_table(torch.from_numpy(np.stack([row[0] for row in results])),
                              torch.tensor([3, 2, 0])).ordered
        sizes = torch.tensor([len(old) for old, new in opts.moves[1:]], dtype=torch.double)
        self.assertEqual(sizes.tolist(), [1., 1., 2.])
        slope = torch.zeros((), dtype=torch.double, requires_grad=True)
        output = risk(log_policy(slope * sizes), losses)
        self.assertEqual(output.chosen_change.item(), 0.)
        update, = torch.autograd.grad(output.expected_change, slope)
        self.assertLess(update.item(), 0.)
        chosen = log_policy(-update * sizes).argmax().item()
        self.assertEqual(chosen, len(opts.moves) - 1)
        self.assertGreater(results[chosen][1]['ndcg10'], results[0][1]['ndcg10'])
        self.assertEqual(opts.work[chosen], opts.work[0])

    def test_keep_only(self):
        gate = torch.tensor(1., requires_grad=True)
        raw = torch.empty(0, requires_grad=True)
        result = risk(log_policy(raw, gate), torch.tensor([.4]))
        self.assertEqual(result.keep_probability.item(), 1.)
        result.expected_change.backward()
        self.assertEqual(gate.grad.item(), 0.)
        self.assertEqual(raw.grad.numel(), 0)

    def test_refuse_mismatch(self):
        p = log_policy(torch.zeros(2))
        for losses in (torch.ones(2), torch.ones(3, requires_grad=True), torch.full((3,), torch.nan)):
            with self.assertRaises(ValueError):
                risk(p, losses)
        with self.assertRaises(ValueError):
            risk(p + 1, torch.ones(3))
        with self.assertRaises(ValueError):
            log_policy(torch.zeros(2), torch.zeros(2))
        with self.assertRaises(ValueError):
            log_policy(torch.tensor([float('inf')]))
        with self.assertRaises(ValueError):
            judged_table(torch.ones((2, 3), requires_grad=True), torch.tensor([2, 3, 0]))
