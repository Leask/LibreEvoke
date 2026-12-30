"""Source-only transfer must equal the locked fold objective on the same bank."""

import unittest

import numpy as np
from scipy import sparse

from l2_projection import ARMS
from l2_projection_fit import targets
from l2_shape_fit import ranked
from l2_hi_freeze import eligible, inputs


class TransferFit(unittest.TestCase):
    def test_gate(self):
        fits = {k: dict(human=-.01, alignment=.01) for k in ARMS}
        self.assertFalse(eligible(fits))
        fits['Token']['alignment'] += .001
        self.assertTrue(eligible(fits))
        fits['Mean']['human'] = .001
        self.assertFalse(eligible(fits))

    def test_full_matches_training_side(self):
        rng = np.random.default_rng(12)
        docs = sparse.csr_matrix(rng.random((36, 64)))
        # Spread judgments across more rows so each query has 32 opponents.
        known = [(np.arange(i, i + 2), np.array([0, 1])) for i in range(0, 36, 2)]
        q = sparse.csr_matrix(rng.random((18, 64)))
        scores = (q @ docs.T).toarray()
        dense = rng.random((18, 36, 1))
        swap = np.roll(np.arange(18), 1)
        top = np.stack([ranked(s, np.arange(36), p[0]) for p, s in zip(known, scores, strict=True)])
        split = dict(fold=np.r_[np.ones(18), 0], wrong_0=swap, opponents_0=top)
        _, reference = targets(q, known + [(np.array([36]), None)], split, scores, docs, dense, 0)
        actual = inputs(q, known, swap, scores, docs, dense, top)
        for x, y in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(x, y)
        top[0, 0] = 0
        with self.assertRaises(AssertionError):
            inputs(q, known, swap, scores, docs, dense, top)


if __name__ == '__main__':
    unittest.main()
