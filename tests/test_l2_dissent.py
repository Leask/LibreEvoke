"""Independent checks for the warning mechanism and its negative controls."""

import unittest

import numpy as np
from scipy import sparse
import torch

from l2_dissent import (ARMS, KEYS, balanced, basis, context, decide, emit, problem,
                        robust_move, turnover, warning_flags)


class DissentTest(unittest.TestCase):
    def setUp(self):
        self.q = sparse.csr_matrix([[1., .25, 0.], [0., .5, .125]], dtype=np.float32)
        self.d = sparse.csr_matrix([[1., 0., 0.], [0., 1., 0.], [.5, 1., .5], [1., .5, 1.]], dtype=np.float32)
        self.phi = basis(self.q, context(self.d))

    def test_query_locality(self):
        theta = np.linspace(-.5, .5, 64)
        v = emit(self.q, self.phi, theta)
        self.assertEqual((v[1] != emit(self.q[1], basis(self.q[1], context(self.d)), theta)).nnz, 0)
        self.assertTrue(np.array_equal(self.phi.sum(1).round(12), np.ones(self.q.nnz)))
        self.assertEqual((self.q != emit(self.q, self.phi, [0.])).nnz, 0)
        self.assertEqual((self.q * .5 != emit(self.q, self.phi, [-.5])).nnz, 0)
        with self.assertRaises(ValueError):
            emit(self.q, self.phi, [.501])

    def test_derivative_and_adversary(self):
        u = torch.tensor([[2., 3., -2.], [-2., -1., -3.]], dtype=torch.double, requires_grad=True)
        self.assertEqual(robust_move(u).tolist(), [0., -6.])
        self.assertTrue(torch.autograd.gradcheck(robust_move, (u,)))

    def test_shuffle_preserves_local_counts(self):
        m = np.arange(1., 65.)
        owner = np.repeat([0, 1], 32)
        warning, sham = warning_flags(m, (-1.) ** m, owner)
        self.assertFalse(np.array_equal(warning, sham))
        np.testing.assert_array_equal(warning.reshape(-1, 8).sum(1), sham.reshape(-1, 8).sum(1))
        warning[:5] = False
        mass = balanced(owner, warning, 2)
        np.testing.assert_allclose(mass.reshape(2, 32).sum(1), [.5, .5])

    def test_protection_only_for_incumbent(self):
        loss, info, _ = problem(self.q, self.d, self.phi, np.zeros(4), np.array([3, 1, 3, 1]),
                                np.array([2, 2]), 1., np.array([0., 1., 1., 0.]), 'cpu')
        self.assertEqual(info['warnings'], 1)
        t = torch.full((64,), -.4, dtype=torch.double)
        self.assertGreater(loss(t, 'Guard').item(), loss(t, 'Robust').item())
        self.assertEqual(loss(-t, 'Alert').item(), loss(-t, 'Human').item())
        # Scalar and vector double kernels may round differently.
        self.assertAlmostEqual(loss(t, 'Guard').item(),
                               loss(t[:1], 'Scalar').item(), delta=1e-14)

    def test_turnover(self):
        y = np.array([2, 1, 0, 3, 3])
        b = np.array([2., 1., 3., 0., 0.])
        z = np.array([1., 1., 0., 0., 0.])
        rescue, damage = turnover(b, z, y, np.array([3, 2]))
        self.assertAlmostEqual(rescue[0], 2. / 3.)
        self.assertAlmostEqual(damage[0], 1. / 6.)
        self.assertTrue(np.isnan(rescue[1]))

    def test_sham_tie_blocks(self):
        rows = {arm: {k: np.zeros(5) for k in KEYS} for arm in ('Weight', 'zero', *ARMS)}
        rows['Guard']['ndcg'][:] = .005
        cost = {arm: dict(count=1, mean=1., p95=1.) for arm in rows}
        cost['zero'] = dict(count=2, mean=2., p95=2.)
        warnings = {arm: float(arm != 'Guard') for arm in ARMS}
        self.assertTrue(decide(rows, cost, warnings)['advance'])
        rows['Shuffle']['ndcg'][:] = .005
        self.assertFalse(decide(rows, cost, warnings)['advance'])
