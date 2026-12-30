"""Independent rank-cell and policy checks, no model or corpus required."""

import unittest

import numpy as np
from scipy import sparse

from l2_window import (CENTERS, EDGES, NAMES, choose, features, integrated, learn,
                       predict, profile, target, utility)
from l2_window_eval import REFS, describe, encode, paired, qualify, stream
from l2_window_run import explicit


def brute(s, b, labels):
    # Enumerate all pairs, not just annotated lines. Sort each open cell afresh.
    edges = set(EDGES)
    for i in range(len(s)):
        for j in range(i):
            if b[i] == b[j]:
                continue
            ratio = (s[j] - s[i]) / (b[i] - b[j])
            if 2. ** EDGES[0] < ratio < 2. ** EDGES[-1]:
                edges.add(float(np.log2(ratio)))
    answer = np.zeros(7)
    points = sorted(edges)
    for lo, hi in zip(points, points[1:]):
        x = (lo + hi) / 2.
        scores = s + 2. ** x * b
        pos = np.argmin(np.abs(CENTERS - x))
        answer[pos] += explicit(scores, *labels)[0] * (hi - lo)
    return answer


class WindowTest(unittest.TestCase):
    def test_full_cell_enumeration(self):
        rng = np.random.default_rng(413)
        for n in [3, 10, 12, 31]:
            s, b = rng.integers(0, 20, (2, n)).astype(float)
            s[0] = b[0] = 0.
            s[1], b[1] = s[2], b[2]
            labels = (np.arange(n), *target(rng.integers(1, 5, n), False))
            expected = brute(s, b, labels)
            actual = integrated(s, b, labels[0], labels[1], audit=True)
            np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=0.)

    def test_cross_at_center_and_permanent_ties(self):
        s = np.array([2., 2., 0., 0.])
        b = np.array([0., 0., 2., 0.])
        gold = (np.array([0]), np.ones(1), np.ones(1))
        expected = brute(s, b, gold)
        np.testing.assert_allclose(integrated(s, b, gold[0], gold[1], True), expected)
        self.assertNotAlmostEqual(expected[3], utility(s + b, *gold)[0])

    def test_zero_channels_and_boundary_ties(self):
        row = np.r_[np.ones(115), np.zeros(10)]
        args = np.array([0, 54, 119]), *target([1, 1, 1], True)
        np.testing.assert_allclose(utility(row, *args), explicit(row, *args))
        np.testing.assert_allclose(utility(row * 0., *args), [0., 0.])
        np.testing.assert_allclose(integrated(row, row * 0., *args[:2], True), explicit(row, *args)[0])
        np.testing.assert_array_equal(profile(np.zeros(0), np.zeros(0), 203), np.zeros(6))

    def test_action_ties(self):
        y = np.zeros((3, 7))
        y[1, [1, 6]] = 1.
        y[2, [1, 5]] = 1.
        np.testing.assert_array_equal(choose(y), [0, -2, -2])

    def test_control_estimators(self):
        x = np.arange(12).reshape(1, -1) * np.arange(-4, 5)[:, None]
        y = np.zeros((len(x), 7))
        y[:4, 0] = y[5:, 6] = 1.
        model = learn(x, y, np.zeros_like(y))
        actions = predict(x, model)
        self.assertEqual(actions['Window'][0], -3)
        self.assertEqual(actions['Window'][-1], 3)
        self.assertTrue(np.all(actions['Point'] == 0))
        self.assertTrue(np.all(actions['Static'] == -3))
        for k in NAMES:
            np.testing.assert_array_equal(actions[k], predict(x, learn(x, y, y * 0.))[k])

    def test_mixed_score_replay(self):
        q = sparse.csr_matrix(([2., 1., 3.], [3, 32768, 3], [0, 2, 3]), shape=(2, 32769))
        docs = sparse.csc_matrix(([1., .5, 4.], ([0, 1, 2], [3, 3, 32768])), shape=(3, 32769))
        z = features(q, docs)
        self.assertEqual(z.shape, (2, 12))
        np.testing.assert_array_equal(z[1, 6:], np.zeros(6))
        centers = np.array([1, -1])
        v = encode(q, centers, 'Window')
        ref = [np.array([[2., 1., 0.], [3., 1.5, 0.]]), np.array([[0., 0., 4.], [0., 0., 0.]])]
        label = (np.array([2]), np.ones(1), np.ones(1))
        result = stream(v, docs, [label, label], ref, centers)
        np.testing.assert_array_equal(result, [[1., 1.], [0., 0.]])

    def test_cluster_and_noninferiority(self):
        scores = {k: np.zeros((4, 2)) for k in REFS}
        scores['Window'] = np.full((4, 2), .01)
        overall = describe(paired(scores, np.array([1, 1, 2, 3]), 1))
        arms = dict(Window=dict(bytes=1, mean=1, p95=1), Full=dict(bytes=2, mean=2, p95=2))
        domains = {k: dict(delta=overall, arms=arms) for k in ['FiQA', 'Antique']}
        self.assertTrue(qualify(overall, domains)['advance'])
        overall['Point']['ndcg']['mean'] = .001
        self.assertFalse(qualify(overall, domains)['advance'])
        overall['Point']['ndcg']['mean'] = .01
        overall['Semantic']['recall']['ci'][0] = -.0021
        self.assertFalse(qualify(overall, domains)['advance'])
