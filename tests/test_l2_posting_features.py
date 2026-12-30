"""Verify collision controls, KL components and identity at step zero."""

import unittest

import numpy as np
from scipy import sparse
import torch

from l2_posting_features import DIM, SEED, Interact, codes, conditional, derange
from l2_posting_fit import decide, fit


class PostingFeatureTest(unittest.TestCase):
    def test_codes(self):
        raw = np.array([[2., 1., 0.], [0., 2., 0.], [1., 3., 0.]])
        bank = codes(sparse.csr_matrix(raw))
        signs = 2. * np.random.default_rng(SEED).integers(0, 2, size=(3, DIM), dtype=np.int8) - 1.
        expected = (raw[:, :2] - raw[:, :2].mean(0)).T @ signs
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_array_equal(bank[:2], expected.astype(np.float16))
        np.testing.assert_array_equal(bank[2], 0.)
        for n in [2, 64, 65, 129, 200]:
            perm = derange(np.arange(n), np.ones((n, 3)))
            self.assertTrue(np.all(perm != np.arange(n)))
            np.testing.assert_array_equal(np.sort(perm), np.arange(n))

    def test_kl(self):
        a = np.array([[3., 1., 2., 0.]])
        b = np.array([[2., 2., 2., 0.]])
        result = conditional(a, b, a, np.array([[8, 8, 1, 0]]))
        self.assertAlmostEqual(result['between'], 0.)
        self.assertGreater(result['within'], .01)

    def test_interaction(self):
        torch.set_num_threads(1)
        batch = torch.ones(8, 4, 772 + DIM)
        batch[:, 0, 772:] *= -1.
        t = dict(x=batch, base=torch.ones(8, 4))
        y = torch.ones_like(t['base'])
        y[:, 0] = 2.
        raw = Interact().net(batch)
        torch.testing.assert_close(raw, torch.zeros_like(raw))
        model, log = fit(t, y)
        self.assertEqual(len(log), 4)
        self.assertTrue(torch.isfinite(model.net(batch)).all())

    def test_no_geometry_claim(self):
        t = {k: dict(eliminated=0., within=.2) for k in ('Native', 'Atom', 'Displaced')}
        t['Posting'] = dict(eliminated=.1, within=.15)
        t['Identity'] = dict(eliminated=.09, within=.17)
        self.assertEqual(decide(t), dict(fit_signal=True, geometry=False))
