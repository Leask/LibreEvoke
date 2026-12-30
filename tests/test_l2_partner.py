"""Synthetic full-background checks. No corpus or CUDA required."""

import unittest

import numpy as np
from scipy import sparse
import torch

from l2_partner import K, batch_data, budget, emphasize, objective, top, top_background
from l2_partner_fit import fold_fit
from l2_partner_mine import Miner, lexical_cache, scores


class PartnerTest(unittest.TestCase):
    def test_swaps_and_budget(self):
        base = torch.ones(3, 128)
        proposal = base.clone()
        proposal[:, 65] = 1.5
        df = torch.ones_like(base, dtype=torch.long)
        df[1, 65] = 2
        proposal.requires_grad_()
        out, keep, rejected = budget(base, df, top(base), proposal)
        self.assertEqual(rejected.tolist(), [False, True, False])
        torch.testing.assert_close(out.sum(1), base[:, :64].sum(1))
        self.assertEqual(keep[0, 0], 65)
        self.assertEqual(int((out[1, 64:] > 0).sum()), 0)
        out[:, 96].sum().backward()
        self.assertTrue((proposal.grad[:, 96] > 0).all())

    def test_weights(self):
        q = torch.arange(K, dtype=torch.double)[None]
        perm = torch.arange(K).flip(0)[None]
        w = emphasize(q, 'Paired')
        self.assertEqual(float(w.sum()), K)
        self.assertEqual(float(w.min()), .5)
        self.assertEqual(float(w.max()), 1.5)
        torch.testing.assert_close(w.flip(1), emphasize(q, 'Sham', perm))
        torch.testing.assert_close(emphasize(q * 0., 'Paired'), torch.ones_like(q))
        scores0 = torch.zeros((1, K + 2), dtype=torch.double)
        v = objective(scores0, torch.ones(1), w, torch.tensor([[True, False]]))
        self.assertAlmostEqual(float(v), np.log(17.))

    def test_competitors(self):
        s = torch.ones(1, 37)
        s[0, 32] = 2.
        out = top_background(s, torch.tensor([[32, 1]]))
        self.assertEqual(out.tolist(), [[0] + list(range(2, 17))])

    def test_mining_and_isolation(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(344)
        n = 12
        bank = torch.tensor(rng.random((84, 42)), dtype=torch.float16)
        q = sparse.csr_matrix(rng.random((n, 84)).astype(np.float32))
        roles = np.arange(n) // 2 % 3
        win = q.sign()
        context = rng.random((n, 768)).astype(np.float16)
        df = np.arange(84)
        lex = lexical_cache(q, sparse.csr_matrix(bank.T.float().numpy()))
        gold = [[i] for i in range(n)]

        def build():
            data = batch_data(q, win, context, np.arange(n + 1), df, 'cpu')
            miner = Miner(data, bank, torch.tensor(data['keys']), lex, gold)
            return data, miner

        data, miner = build()
        ids = np.array([1, 4, 3])
        x = miner.initial[ids]
        doc, word, donor, _, bg, complete = miner.mine(ids, x, data['keep'][ids], .1, full=True)
        selected = scores(x, doc, word)
        full = miner.initial[:, :84].double() @ bank.double() + .1 * lex
        torch.testing.assert_close(complete, full[ids])
        torch.testing.assert_close(donor, full[ids ^ 1].gather(1, bg))
        torch.testing.assert_close(selected[:, :K], full[ids].gather(1, bg))
        for i, row in zip(ids, bg, strict=True):
            self.assertNotIn(i, row.tolist())
            self.assertNotIn(i ^ 1, row.tolist())

        def fit():
            args = build()
            return fold_fit('Paired', 1, roles, *args, .1, torch.ones(n), steps=2)[0]

        one = fit()
        context[roles == 1] = 0.
        for i in np.flatnonzero(roles == 1):
            gold[i] = [36]
        other = fit()
        for k in one:
            if k not in ('pred', 'fallback'):
                np.testing.assert_array_equal(one[k], other[k])
