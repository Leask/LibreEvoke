"""Exact feasible identities versus enumerating every small support assignment."""

from collections import Counter
from itertools import combinations, product
import random
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from l3_support_control import control


def matrix(rows, width=7):
    a = np.zeros((len(rows), width))
    for i, row in enumerate(rows):
        for k in row:
            a[i, k] = 10 * i + k + 1
    return csr_matrix(a)


def brute(chosen, options):
    degrees = Counter(k for row in chosen for k in row)
    alt = [list(combinations(sorted(valid), len(old))) for old, valid in zip(chosen, options, strict=True)]
    free = set()
    for allocation in product(*alt):
        if Counter(k for row in allocation for k in row) == degrees:
            for i, row in enumerate(allocation):
                free.update((i, key) for key in chosen[i] - set(row))
    return free


class Control(unittest.TestCase):
    def test_only_three_way_exchange(self):
        old = matrix([{5, 6}] * 3)
        chosen = matrix([{0, 5}, {1, 5}, {2, 5}])
        options = matrix([{0, 1, 5, 6}, {1, 2, 5, 6}, {0, 2, 5, 6}])
        query = matrix([{0, 1}, {1}, {5}, {3, 4}])
        out, stats = control(old, chosen, options, query, 19)
        self.assertEqual(stats, dict(added=3, movable=3, moved=3, visits=3,
                                    movable_visits=3, moved_visits=3, cycles={3: 1}))
        self.assertEqual(out.indices.tolist(), [1, 5, 2, 5, 0, 5])
        np.testing.assert_array_equal(out.data, chosen.data)
        self.assertNotEqual((query @ chosen.T - query @ out.T).nnz, 0)

    def test_all_legal_alternatives_blocked_by_df(self):
        old = matrix([{6}] * 3)
        new = matrix([{0}, {1}, {2}])
        pool = matrix([{6, 0, 1}, {6, 1, 2}, {6, 2, 3}])
        out, stats = control(old, new, pool, matrix([{0}]), 9)
        self.assertFalse(stats['movable'])
        self.assertEqual((out - new).nnz, 0)
        self.assertEqual(control(old, old, pool, matrix([{6}]), 9)[1]['added'], 0)

    def test_movable_individually_not_simultaneously(self):
        old = matrix([{6}] * 3)
        new = matrix([{0}, {1}, {2}])
        pool = matrix([{6, 0, 1, 2}, {6, 0, 1}, {6, 0, 2}])
        _, stats = control(old, new, pool, matrix([{6}]), 1)
        self.assertEqual((stats['movable'], stats['moved'], stats['moved_visits']), (3, 2, 0))

    def test_original_deletions_cannot_return(self):
        old = matrix([{1}, {0}])
        new = matrix([{0}, {1}])
        pool = matrix([{1, 0}, {1, 0}])
        out, stats = control(old, new, pool, matrix([{0}]), 1)
        self.assertEqual(stats['movable'], 0)
        self.assertEqual((out - new).nnz, 0)

    def test_exhaustive_small_instances(self):
        rng = random.Random(3051)
        q = matrix([{0, 2}, {1, 5}, {4}, {2, 5, 6}])
        for seed in range(120):
            n = rng.randint(2, 4)
            options = [set(rng.sample(range(4), rng.randint(1, 4))) for _ in range(n)]
            chosen = [set(rng.sample(sorted(pool), rng.randint(0, min(2, len(pool))))) for pool in options]
            free = brute(chosen, options)
            old = matrix([{4, 5, 6}] * n)
            new = matrix([row.union(range(4 + len(row), 7)) for row in chosen])
            valid = matrix([row.union({4, 5, 6}) for row in options])
            out, stats = control(old, new, valid, q, seed)
            self.assertEqual(stats['movable'], len(free))
            self.assertEqual(stats['movable_visits'], sum(q[:, k].nnz for _, k in free))
            self.assertEqual(bool(stats['moved']), bool(free))
            self.assertEqual(stats['moved'], sum(k * v for k, v in stats['cycles'].items()))
            removed = set()
            for i, original in enumerate(chosen):
                remain = set(out[i].indices)
                removed.update((i, k) for k in original - remain)
                self.assertTrue(remain <= set(valid[i].indices))
                self.assertEqual(sorted(new[i].data), sorted(out[i].data))
                for key in range(4, 7):
                    self.assertEqual(new[i, key], out[i, key])
            self.assertTrue(removed <= free)
            self.assertEqual(len(removed), stats['moved'])
            self.assertEqual(stats['moved_visits'], sum(q[:, k].nnz for _, k in removed))
            for i in range(q.shape[0]):
                self.assertEqual(sum(new[:, k].nnz for k in q[i].indices),
                                 sum(out[:, k].nnz for k in q[i].indices))
            repeat, _ = control(old, new, valid, q, seed)
            self.assertEqual((repeat - out).nnz, 0)

    def test_reject_bad_proposals(self):
        old, picked = matrix([{2}]), matrix([{1}])
        with self.assertRaisesRegex(ValueError, 'Outside'):
            control(old, picked, old, old, 1)
        with self.assertRaisesRegex(ValueError, 'Row budget'):
            control(old, matrix([{1, 2}]), old, old, 1)
        with self.assertRaisesRegex(ValueError, 'Positive'):
            control(old, -picked, old, old, 1)
