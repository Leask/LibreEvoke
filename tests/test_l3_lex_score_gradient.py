"""Optional CPU PyTorch integration; synthetic, no model or training data."""

from itertools import product
import unittest

import torch

from l3_blind_inputs import present
from l3_slate_replay import replay
from test_l3_lex_score import BIND, DOCS, QUERY, fixture


class Gradient(unittest.TestCase):
    def test_disclosure_and_orientation(self):
        index = fixture(DOCS)
        docs = tuple(BIND)
        params = torch.linspace(.1, .85, 8, dtype=torch.double, requires_grad=True)

        def encoder(role, payload):
            index = (b'q', *docs).index(payload)
            self.assertEqual(role, 'document' if index else 'query')
            return params.roll(index).square() + .01

        def run(tape, signs, mask, *, mistake=False):
            view = present(b'q', docs, signs, tape, mask)
            offsets = index.offsets(view, b'q', QUERY, BIND, .7)
            if mistake:
                # Deliberately detach scores from the displayed documents.
                offsets = offsets[::-1].copy()
            return replay(view, torch.from_numpy(offsets), encoder, (params,), budgets=(4, 6))

        # Disclose the source's first pair irrespective of presentation.
        baseline = None
        for tape in product((False, True), repeat=3):
            full = present(b'q', docs, (1, -1), tape, (True, True))
            left = set(full.documents[:2]) == set(docs[:2])
            mask = (left, not left)
            a = run(tape, (1, -1), mask)
            b = run(tape, (1, 1), mask)
            for x, y in zip((a.scores, a.loss, *a.gradients),
                            (b.scores, b.loss, *b.gradients), strict=True):
                self.assertTrue(torch.equal(x, y))
            if baseline is None:
                baseline = a
            for x, y in ((baseline.loss, a.loss), (baseline.gradients[0], a.gradients[0])):
                torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-12)
            visible = run(tape, (-1, -1), mask)
            wrong = run(tape, (1, -1), mask, mistake=True)
            for other in (visible, wrong):
                self.assertGreater((a.gradients[0] - other.gradients[0]).abs().max().item(), 1e-6)
        self.assertIsNone(params.grad)


if __name__ == '__main__':
    unittest.main()
