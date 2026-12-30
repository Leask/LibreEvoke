"""Atom alignment, KL gradient, shuffle and go/no-go tests."""

import unittest

import numpy as np
import torch

from l2_atom_distill import advance, align, divergence, shuffle


class AtomDistillationTest(unittest.TestCase):
    def test_alignment(self):
        keys = np.array([[8, 0, 4, 0]])
        w = np.array([[1., .5, .25, 0.]])
        source = np.array([[0, 4, 8, 0]])
        raw = np.array([[.5, .25, 1., 0.]])
        teach = np.array([[.75, .25, .75, 0.]])
        out = align(keys, w, source, raw, teach)
        np.testing.assert_array_equal(out, [[.75, .75, .25, 0.]])
        with self.assertRaises(AssertionError):
            align(keys, w, source + 1, raw, teach)

    def test_shuffle(self):
        w = np.array([[10., 9., 8., 7., 6., 5., 4., 3., 2., 1., 0.]] * 2)
        q = w.copy()
        q[0, :10] *= np.linspace(.5, 1.5, 10)
        q[0] *= w[0].sum() / q[0].sum()
        control = shuffle(w, q, [5, 6])
        np.testing.assert_array_equal(control[1], w[1])
        self.assertFalse(np.array_equal(q[0], control[0]))
        scale = control[0, :10] / w[0, :10]
        truth = q[0, :10] / w[0, :10]
        for sl in (slice(0, 8), slice(8, 10)):
            np.testing.assert_allclose(np.sort(scale[sl]) / scale.mean(), truth[sl] / truth.mean())

    def test_gradient_and_limits(self):
        r = torch.zeros((1, 3), dtype=torch.double, requires_grad=True)
        w = torch.tensor([[3., 1., 0.]], dtype=torch.double)
        t = torch.tensor([[1., 3., 0.]], dtype=torch.double)
        divergence(t, w * r.exp()).mean().backward()
        torch.testing.assert_close(r.grad, (w - t) / 4.)
        t = dict(Atom=dict(kl=.1, eliminated=.10), Repair=dict(kl=.11, eliminated=.01),
                 Shuffle=dict(kl=.12, eliminated=.06))
        self.assertTrue(advance(t))
        t['Shuffle']['eliminated'] = .08
        self.assertFalse(advance(t))
