"""Data-free checks of matched semantic support and training isolation."""

import unittest

import numpy as np
from scipy import sparse
import torch

from l2_background import csr, pad, pack_weights
from l2_background_run import on_device
from l2_nolex import decision, suppress
from l2_refresh import fixed_pool, fold_fit


class TestNoLex(unittest.TestCase):
    def test_keys_and_gradients(self):
        raw = dict(base=np.array([[2., 1., .4, 0.]]), cols=np.array([[0, 2, 4, 6]]),
                   active=np.array([[1, 1, 1, 0]], dtype=bool),
                   semantic=np.array([[1, 1, 0, 0]], dtype=bool), order=np.array([[1, 2, 3, 0]]))
        result = suppress(raw, 4)
        np.testing.assert_array_equal(result['active'], raw['active'])
        np.testing.assert_array_equal(result['order'], [[1, 2, 0, 0]])
        values = torch.from_numpy(result['base']).requires_grad_()
        vector = pack_weights(torch.from_numpy(result['cols']), values, 4)
        np.testing.assert_array_equal(vector.detach().numpy(), [[2., 0., 1., 0.]])
        vector.sum().backward()
        np.testing.assert_array_equal(values.grad.numpy(), [[1., 1., 0., 0.]])
        with self.assertRaises(ValueError):
            suppress(raw, 5)

    def test_dynamic_no_lex(self):
        rng = np.random.default_rng(48)
        n, m = 40, 120
        docs = sparse.csr_matrix(rng.random((m, 6), dtype=np.float32))
        dual = [csr(x, 'cpu') for x in (docs, docs.T)]
        gold, valid = pad([[i] for i in range(n)])
        pool, mask = pad([[i, i + 1, i + 2] for i in range(n)])
        cols = np.tile([0, 1, 4, 7], (n, 1))
        a = dict(cols=cols, semantic=cols < 6, base=rng.uniform(.1, .9, (n, 4)),
                 active=cols >= 0, order=np.arange(4 * n).reshape(n, 4),
                 stats=rng.normal(size=(n, 4, 15)), hidden=rng.normal(size=(n * 4, 768)),
                 gold=gold, valid=valid, frontier=pool, mask=mask)
        folds = np.arange(n) % 5

        def train():
            raw = suppress(a, 6)
            ref = fixed_pool(docs, raw, 'cpu')
            state, _ = fold_fit(True, 0, folds, on_device(raw, 'cpu'), dual, torch.ones(n), docs, raw, ref)
            return state

        one = train()
        a['base'][:, -1] *= 20
        a['hidden'][3::4] *= 50
        a['gold'][folds == 0] += 1
        two = train()
        for k in one:
            np.testing.assert_array_equal(one[k], two[k])
        np.testing.assert_array_equal(one['prediction'] > 0., a['semantic'][folds == 0])

    def test_gates(self):
        d = {k: dict(ndcg=dict(mean=.006, ci=[.001, .009]), recall=dict(ci=[-.002, .004]))
             for k in ('B', 'Anchor', 'Q64', 'Full')}
        self.assertTrue(decision(d, True)['replication'])
        d['Q64']['ndcg']['mean'] = .004
        self.assertFalse(decision(d, True)['replication'])
        d['B']['ndcg']['ci'] = [-.006, -.002]
        self.assertTrue(decision(d, True)['retain_for_training'])
