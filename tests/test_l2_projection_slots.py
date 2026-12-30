"""Exact tie probabilities and rank accounting, including cutoff ties."""

from itertools import combinations
import unittest

import numpy as np

from l2_answer_metrics import reference
from l2_projection_slots import CLASSES, decision, exchange, occupancy, slots


class SlotTest(unittest.TestCase):
    def test_uniform_subsets(self):
        for n in range(1, 5):
            for m in range(6):
                places = np.array(list(combinations(range(n + m), n)))
                for j in range(n):
                    freq = np.bincount(places[:, j] - j, minlength=m + 1)
                    np.testing.assert_allclose(occupancy(n, j, m), freq / len(places))

    def test_big_tie(self):
        self.assertAlmostEqual(occupancy(1, 0, 999).sum(), .1)

    def test_single_class(self):
        ids = np.arange(2)
        y = np.array([3, 1])
        for k in range(3):
            bank = np.array([True, True, True, False])
            start = np.array([1., .1, .1, .1])
            start[1 + k] = 2.
            end = start.copy()
            end[0] = 3.
            _, values = exchange(*(slots(x, ids, y, bank) for x in (start, end)))
            want = np.zeros_like(values)
            want[k, 0] = 1. - 1. / np.log2(3.)
            np.testing.assert_allclose(values, want)

    def test_swapping_positives(self):
        ids = np.arange(2)
        y = np.array([3, 3])
        bank = np.array([True, True, False])
        x = np.array([1., 3., 2.])
        _, v = exchange(slots(x, ids, y, bank), slots(x[[1, 0, 2]], ids, y, bank))
        np.testing.assert_allclose(v, 0.)

    def test_double_cutoff(self):
        gen = np.random.default_rng(8328)
        for _ in range(24):
            ids = np.arange(14)
            y = 1 + 2 * (ids < 6)
            bank = np.arange(236) < 93
            rows = gen.integers(1, 5, size=(2, len(bank))).astype(float)
            rows[:, 1] = 0.
            a, b = [slots(x, ids, y, bank) for x in rows]
            bounds, parts = exchange(a, b)
            ref = [reference(x, ids, y, np.zeros(len(y), bool))[:2] for x in rows]
            np.testing.assert_allclose(bounds, ref, atol=1.e-12, rtol=0.)
            np.testing.assert_allclose(parts, -exchange(b, a)[1], atol=1.e-12, rtol=0.)

    def test_both_contrasts(self):
        report = {k: {'ndcg': {c: dict(share=float(c == 'Bank'), ci=[.001, .002]) for c in CLASSES}}
                  for k in ('Amplitude', 'Direction')}
        self.assertEqual(decision(report), 'Bank')
        report['Direction']['ndcg']['Bank']['ci'][0] = 0.
        self.assertEqual(decision(report), 'Mixed')
