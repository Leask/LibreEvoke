"""Counterexamples for shared margin recovery; no learned parameters."""

import json
import unittest

import numpy as np

from l3_train_readout import project
from l3_train_response import (
    EPS, RADIUS, TEMP, certificate, dot, feature, outward, topic, upper,
)


def diag(*nums):
    return np.diag(np.array(nums, dtype=float))


def cases():
    head, base = diag(.25, 0), diag(.15, 0)
    error = diag(1, 2)
    keep = diag(0, -1)
    out = outward(head, base)
    results = {}
    for name, e, k in (
        ('blocked', diag(1, 0), -keep), ('alternative', error, -keep),
        ('unguarded', error, keep * 0), ('joint', error, keep),
        ('no_change', -error, keep),
    ):
        results[name] = dict(certificate(head, base, e, k), outward=dot(e, out))
    results['miss'] = certificate(diag(.25, 0, 0), diag(.15, 0, 0),
                                  diag(1, 1.2, -2), diag(0, 0, 1))
    return results


def exact_budget(w, d, e, k):
    """Distance from 0 to the diagonal utility and spectral half planes."""
    a = np.vstack([e, k, np.eye(2), -np.eye(2)])
    b = np.r_[e @ d, min(0., k @ d), -RADIUS - w, w - RADIUS]
    candidates = [np.zeros(2)]
    for i in range(len(b)):
        candidates.append(a[i] * (b[i] / (a[i] @ a[i])))
        for j in range(i):
            pair = a[[i, j]]
            if np.linalg.det(pair) != 0:
                candidates.append(np.linalg.solve(pair, b[[i, j]]))
    valid = (np.linalg.norm(x) for x in candidates if np.all(a @ x >= b - 1.e-12))
    return min(valid, default=np.inf)


def diagonal_check():
    rng = np.random.default_rng(31123)
    counts = {'possible': {}, 'impossible': {}}
    for _ in range(256):
        w = np.array([.25, rng.uniform(-.25, .25)])
        base = rng.uniform(-.25, .25, 2)
        d = w - base
        e, k = rng.normal(size=(2, 2))
        if e @ d < 0:
            e = -e
        gap = exact_budget(w, d, e, k) - np.linalg.norm(d)
        result = certificate(*(np.diag(x) for x in (w, base, e, k)))
        group = counts['possible' if gap <= EPS else 'impossible']
        key = result['status']
        group[key] = group.get(key, 0) + 1
    return counts


class Response(unittest.TestCase):
    def test_identical_boundary(self):
        data = cases()
        for key in ('alternative', 'unguarded', 'joint'):
            self.assertEqual(data[key]['outward'], data['blocked']['outward'])
            self.assertEqual(data[key]['target'], data['blocked']['target'])
        for key in ('blocked', 'joint'):
            self.assertEqual(data[key]['status'], 'blocked')
            self.assertLess(data[key]['upper_slack'], -EPS)
        self.assertTrue(0 < data['joint']['dual']['p'] < 1)
        for key in ('alternative', 'unguarded'):
            self.assertEqual(data[key]['status'], 'witness')
            self.assertGreaterEqual(data[key]['primal']['error'], .1 - EPS)
        self.assertEqual(data['no_change']['status'], 'no_positive_target')
        # A22=.1 is feasible: error .12 and retention 0. A coarse grid misses it.
        self.assertEqual(data['miss']['status'], 'unresolved')
        self.assertLess(data['miss']['lower_slack'], 0.)
        self.assertGreaterEqual(data['miss']['upper_slack'], 0.)

    def test_same_query_projection(self):
        rng = np.random.default_rng(31121)
        w = np.array([.125, 2., .375, 1., .25], dtype=float)
        inputs = rng.normal(size=(2, len(w), 128))
        h, e = inputs / np.linalg.norm(inputs, axis=2, keepdims=True)
        docs = rng.integers(0, 17, size=(2, len(w))) / 16.
        base, head = rng.normal(size=(2, 128, 128)) * .003
        normal = outward(head, base)
        np.testing.assert_array_equal(normal, 0.)
        view = project(np.arange(len(w)), w, h, e, np.stack([base, head]))
        # Both lexical scores have nonzero, different contributions.
        scores = (view.weights @ docs.T + [.03, .05]) / TEMP
        margins = scores[:, 0] - scores[:, 1]
        j = feature(w, h, e, docs[0] - docs[1])
        self.assertAlmostEqual(dot(head, j), margins[2] - margins[0], places=11)
        _, forms, values, _ = topic([j, None], [margins, None], head - base, normal)
        np.testing.assert_allclose(forms.sum(axis=0), .5 * j, atol=1.e-14)
        self.assertAlmostEqual(values[:, 0, 0].sum(), (margins[2] - margins[1]) / 2)
        np.testing.assert_allclose(feature(w, h, e, np.ones_like(w)), 0.)

    def test_active_128(self):
        # Four atoms: two opposite token states for each of two basis vectors.
        e = np.eye(128)[[0, 0, 1, 1]]
        h = e.copy()
        h[1::2] *= -1
        w = np.ones(4)
        head, base = (np.zeros((128, 128)) for _ in range(2))
        head[0, 0], base[0, 0] = .25, .15
        error = feature(w, h, e, [.5, -.5, 1., -1.])
        keep = feature(w, h, e, [0., 0., -.5, .5])
        self.assertAlmostEqual(dot(error, outward(head, base)), .1 / TEMP)
        self.assertEqual(certificate(head, base, error, keep)['status'], 'blocked')
        self.assertEqual(certificate(head, base, error, -keep)['status'], 'witness')

    def test_rotation_and_bounds(self):
        rng = np.random.default_rng(31122)
        head = diag(.25, .25, .1)
        base = np.array([[.1, -.07, 0.], [.07, .2, 0.], [0., 0., .12]])
        out = outward(head, base)
        np.testing.assert_allclose(out, diag(.15, .05, 0.), atol=1.e-14)
        self.assertAlmostEqual(dot(out, head - base - out), 0.)
        for _ in range(40):
            u, v = (np.linalg.qr(rng.normal(size=head.shape))[0] for _ in range(2))
            got = outward(u @ head @ v, u @ base @ v)
            np.testing.assert_allclose(got, u @ out @ v, atol=1.e-14)
            g, r = rng.normal(size=(2, 3, 3))
            step = RADIUS * u @ v - head
            self.assertLessEqual(dot(g, step), upper(head, g, r, np.linalg.norm(step)))

    def test_signs_before_means(self):
        d = diag(.125, .125)
        normal = diag(.125, 0.)
        mats = [diag(2, -1), diag(-1, 0), diag(1, -2), diag(0, 1), None]
        margins = [(-1., -1., -.875), (-1., -1., -1.125),
                   (1., 1., .875), (0., 0., .125), None]
        counts, _, y, conflicts = topic(mats, margins, d, normal)
        np.testing.assert_array_equal(conflicts, 0)
        np.testing.assert_array_equal(counts, [2, 1, 1, 1])
        np.testing.assert_allclose(y[:, 0, 0], y[:, 1, 0] + y[:, 2, 0])
        np.testing.assert_allclose(y[0, 0, 3:6], [0., .025, .025])
        np.testing.assert_allclose(y[1, 0, 6:], [-.025, 0., .025])
        self.assertEqual(y[2, 0, 3:].sum(), 0.)
        self.assertEqual(y[1, 1, 0], .025)
        self.assertEqual(y[1, 2, 0], -.05)

    def test_diagonal_oracle(self):
        data = diagonal_check()
        self.assertEqual(set(data['possible']) - {'unresolved'}, {'witness'})
        self.assertEqual(set(data['impossible']) - {'unresolved'}, {'blocked'})

    def test_roundoff_guard(self):
        q = np.array([[1., 1.], [1., -1.]])
        q = np.kron(q, q) / 2.
        head = q @ diag(.234375, .25, .25, .25)
        base = q @ diag(.21874999999374994, .25, .25, .245)
        e = q @ diag(16, 16, 16, 0)
        result = certificate(head, base, e, e * 0.)
        self.assertGreater(result['target'][0], .25 + EPS)
        self.assertNotEqual(result['status'], 'witness')

    def test_harm_guard(self):
        w, b = diag(.25, 0), diag(.15, 0)
        e = diag(1, 1)
        allowed = certificate(w, b, e, -e)
        self.assertEqual(allowed['target'], [.1, -.1])
        self.assertEqual(allowed['status'], 'witness')
        self.assertEqual(certificate(w, b, e, diag(0, -1))['status'], 'blocked')
        interior = diag(.24, 0)
        np.testing.assert_array_equal(outward(interior, b), 0.)
        self.assertEqual(certificate(interior, b, diag(1, 0), e * 0.)['status'],
                         'blocked')

    def test_opposite_observed_sign(self):
        d = diag(.1, 0.)
        scores = [(-1., -1., -1. - 4.e-11)]
        result = topic([diag(4.e-10, 0.)], scores, d, d)
        self.assertLess(result[2][0, 0, 0], 0.)
        np.testing.assert_array_equal(result[3], [1, 0, 0])

    def test_inputs(self):
        z = diag(0., 0.)
        for bad in (np.zeros((1, 2)), diag(1, 0), diag(np.nan, 0)):
            with self.assertRaises(ValueError):
                certificate(bad, z, z, z)
        for scores in (None, [0., 1., 2.], [0., 0., np.inf]):
            with self.assertRaises(ValueError):
                topic([z], [scores], z, z)
        with self.assertRaises(ValueError):
            feature([0.], np.eye(128)[:1], np.eye(128)[:1], [1.])
        self.assertEqual(certificate(z, z, z, z)['status'], 'no_positive_target')


if __name__ == '__main__':
    print(json.dumps(dict(cases=cases(), crosscheck=diagonal_check()),
                     allow_nan=False, sort_keys=True))
    unittest.main()
