"""End-to-end, synthetic, CPU-only checks on the training and held paths."""

import unittest

import numpy as np
from scipy import sparse

from l2_background import csr, pad
from l2_background_data import grade, matrix
from l2_background_run import certify, checks, fit_fold, on_device


class TestBackground(unittest.TestCase):
    def test_evidence(self):
        rng = np.random.default_rng(443)
        n, m, width = 256, 120, 12
        docs = sparse.csr_matrix(rng.random((m, width), dtype=np.float32))
        dual = [csr(x, 'cpu') for x in (docs, docs.T)]
        base = rng.uniform(.4, .9, (n, 4))
        cols = np.tile([0, 1, 2, 5], (n, 1))
        gold, valid = pad([[i % m] for i in range(n)])
        front, mask = pad([[i % m, (i + 3) % m] for i in range(n)])
        order = np.arange(4 * n).reshape(n, 4)
        raw = dict(cols=cols, base=base, stats=rng.normal(size=(n, 4, 15)),
                   active=base > 0, semantic=cols < 5, order=order, shuffled=order[:, [1, 2, 0, 3]],
                   gold=gold, valid=valid, frontier=front, mask=mask,
                   hidden=rng.normal(size=(4 * n, 768)),
                   Distilled=rng.normal(size=front.shape), Blank=np.zeros(front.shape))
        data = on_device(raw, 'cpu')
        folds = np.arange(n) % 5
        temp, _ = certify(data, docs, dual)
        for arm in ('Local', 'Global', 'Shuffled', 'Distilled', 'Blank'):
            held, pred, curve, _ = fit_fold(arm, 0, data, folds, dual, temp, epochs=1)
            self.assertTrue(np.isfinite(pred).all() and np.isfinite(curve).all())
            np.testing.assert_array_equal(held, np.flatnonzero(folds == 0))
            x = matrix(cols[held], pred, width)
            scores = grade(x, docs, gold[held].tolist())
            self.assertEqual(scores.shape, (len(held), 2))
        # Neither held labels nor held teacher scores may affect a trained head.
        _, a, _, state = fit_fold('Distilled', 0, data, folds, dual, temp, epochs=1)
        data['gold'][held] = (data['gold'][held] + 7) % m
        data['Distilled'][held] *= -1
        _, b, _, altered = fit_fold('Distilled', 0, data, folds, dual, temp, epochs=1)
        np.testing.assert_array_equal(a, b)
        for name in state:
            np.testing.assert_array_equal(state[name], altered[name])

    def test_baseline_requirements(self):
        def point(low):
            return {'ndcg': {'mean': .009, 'ci': [.001, .02]}, 'recall': {'ci': [low, .003]}}

        delta = {'Local-' + key: point(-.002) for key in ('Full', 'Q64', 'Anchor')}
        self.assertTrue(checks(delta, ['Local'])[0]['Local']['eligible'])
        delta['Local-Anchor'] = point(-.003)
        self.assertFalse(checks(delta, ['Local'])[0]['Local']['eligible'])

    def test_collision(self):
        with self.assertRaises(ValueError):
            matrix(np.array([[1, 1]]), np.ones((1, 2)), 4)
