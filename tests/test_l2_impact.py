"""CPU tests for rank projection, fixed support and held-fold isolation."""

import unittest

import numpy as np
from scipy import sparse
import torch

from l2_impact import ARMS, correction, features, gather, grade, impacts, sham
from l2_impact_fit import fit, fitting, predict
from l2_partner import K, ViewHead, batch_data


class ProjectionTest(unittest.TestCase):
    def test_nearest(self):
        z = np.zeros((4, K + 2))
        z[:, 0] = 1.
        z[:, K] = [2., .1, 1., .1]
        z[:, K + 1] = [5., 0., 20., .1]
        valid = np.ones_like(z, dtype=bool)
        valid[1, -1] = False
        diff = correction(z, valid)
        np.testing.assert_array_equal(diff[0], 0.)
        np.testing.assert_allclose(diff[1, [0, K, K + 1]], [-.5, .5, 0.])
        np.testing.assert_allclose(diff[2, [0, K, K + 1]], [-.05, .05, 0.])
        np.testing.assert_allclose(diff[3, [0, K, K + 1]], [-2 / 3, 1 / 3, 1 / 3])
        np.testing.assert_allclose(correction(z + 8., valid), diff, atol=1.e-12)
        control = sham(diff, [0, 1, 2, 3], 11)
        np.testing.assert_array_equal(control[:, K:], diff[:, K:])
        np.testing.assert_array_equal(np.sort(control[:, :K]), np.sort(diff[:, :K]))
        self.assertFalse(np.array_equal(diff, control))

    def test_padding(self):
        z = torch.randn(3, K + 2, requires_grad=True)
        valid = torch.ones_like(z, dtype=torch.bool)
        valid[0, -1] = False
        for arm in ARMS:
            loss = grade(arm, torch.zeros_like(z), valid, z, torch.zeros_like(z))
            g, = torch.autograd.grad(loss, z)
            self.assertEqual(g[0, -1].item(), 0.)
            self.assertTrue(torch.isfinite(g).all())

    def test_identity_and_fit(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(4)
        q = sparse.csr_matrix(rng.random((40, 68), dtype=np.float32))
        owner = q.sign()
        states = rng.normal(size=(40, 768)).astype(np.float16)
        d = sparse.csr_matrix(rng.random((32, 68), dtype=np.float32))
        a = batch_data(q, owner, states, np.arange(41), d.getnnz(axis=0), 'cpu')
        data = features(a)
        model = ViewHead()
        y = impacts(model, data['x'], data['base'])
        torch.testing.assert_close(y, data['base'], atol=0., rtol=0.)
        y[:, 0].mean().backward()
        self.assertGreater(model.net[-1].weight.grad.norm().item(), 0.)
        docs = np.tile(np.arange(K + 1), (40, 1))
        values = gather(d, docs, data['keys'].numpy())
        score = (data['base'].double().numpy()[:, :, None] * values).sum(1)
        slates = dict(folds=np.arange(40) % 5, doc=docs[None], tau=np.ones((1, 40)),
                      lex=np.zeros_like(score)[None], frozen=score[None],
                      valid=np.ones_like(score, dtype=bool), ids=np.arange(40))
        train = fitting(data, slates, d, 0)
        held = slates['folds'] == 0
        slates['frozen'][0, held] = np.nan
        slates['doc'][0, held] = -1
        altered = fitting(data, slates, d, 0)
        for k in train:
            torch.testing.assert_close(train[k], altered[k], atol=0., rtol=0.)
        for arm in ARMS:
            model, history = fit(arm, 0, train, steps=1)
            self.assertEqual(len(history), 1)
            w = predict(model, data, np.flatnonzero(held))
            np.testing.assert_allclose(w.sum(1), data['base'].numpy()[held].sum(1), rtol=1.e-6)
