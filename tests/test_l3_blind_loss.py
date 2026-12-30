"""Counterfactuals on all loss fields, using only redacted views."""

from itertools import product
import unittest

import torch

from l3_anchor_loss import controls
from l3_blind_inputs import present
from test_l3_blind_inputs import DOCS, MASKS, SIGNS, TAPE


def evaluate(views):
    values = dict(zip(DOCS, [3., -2., 1., -1., .25]))
    scores = torch.tensor([[values[d] for d in v.documents] for v in views],
                          dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([v.directions for v in views], dtype=torch.long)
    losses = controls(scores, labels)
    gradients = [torch.autograd.grad(x.sum(), scores, retain_graph=True)[0] for x in losses]
    return losses, gradients


class LossExposure(unittest.TestCase):
    def test_each_invisible_sign(self):
        pairs = []
        for tape, mask, signs in product(TAPE, MASKS, SIGNS):
            for j, visible in enumerate(mask):
                if not visible:
                    flipped = list(signs)
                    flipped[j ^ int(tape[0])] *= -1
                    pairs.append((present(b'q', DOCS, signs, tape, mask),
                                  present(b'q', DOCS, tuple(flipped), tape, mask)))
        self.assertEqual(len(pairs), 128)
        self.assertTrue(all(a == b for a, b in pairs))
        (l1, g1), (l2, g2) = map(evaluate, zip(*pairs))
        for a, b in zip((*l1, *g1), (*l2, *g2)):
            self.assertTrue(torch.equal(a, b) and torch.isfinite(a).all())

    def test_full_input_is_not_a_blind_request(self):
        views = [present(b'q', DOCS, (1, b), TAPE[0], (True, True)) for b in (1, -1)]
        loss, grad = evaluate(views)
        self.assertEqual(*loss.blind.tolist())
        self.assertTrue(torch.equal(*grad[1].unbind()))
        self.assertNotEqual(*loss.observed.tolist())
        self.assertFalse(torch.equal(*grad[2].unbind()))
