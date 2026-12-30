"""Authored-only checks for D192 change attribution. No checkpoint required."""

from itertools import combinations
import unittest

import numpy as np

from l3_document_batch import Block, cache_effect, compare, radius


def block(*rows):
    tokens, keys, weights = zip(*rows, strict=True)
    csr = dict(ptr=np.arange(len(tokens) + 1, dtype=np.int32),
               keys=np.asarray(keys, dtype=np.uint16),
               weights=np.asarray(weights, dtype=np.float16))
    traces = {t: dict(backbone=1, transferred=2, pool=3) for t in tokens}
    return Block(list(tokens), csr, traces)


class TestRadius(unittest.TestCase):
    def test_signed_difference(self):
        self.assertEqual(radius([3, -4]), 4.)
        self.assertEqual(radius([3, 4, -4]), 5.)
        self.assertEqual(radius([-3, -4, 4]), 5.)
        self.assertEqual(radius([0., 0.]), 0.)
        self.assertEqual(radius([1.] * 192), 8.)

    def test_exhaustive_support(self):
        rng = np.random.default_rng(313)
        for k in range(1, 7):
            for _ in range(12):
                x = rng.integers(-5, 6, size=6)
                candidates = [0.]
                for n in range(1, k + 1):
                    for indices in combinations(range(len(x)), n):
                        d = x[list(indices)]
                        if d.min() >= 0 or d.max() <= 0:
                            candidates.append(float(np.linalg.norm(d)))
                self.assertAlmostEqual(radius(x, k), max(candidates))

    def test_invalid(self):
        for x, k in (([], 1), ([1], False), ([2], 0), ([[1]], 2), ([np.inf], 4)):
            with self.assertRaises(ValueError):
                radius(x, k)


class TestContrast(unittest.TestCase):
    def setUp(self):
        self.ref = block((b'a', 1, 2), (b'b', 4, 3), (b'b', 4, 3))

    def test_permutation_and_distinct_positions(self):
        swapped = block((b'b', 4, 3), (b'a', 1, 2))
        stats = compare(self.ref, [swapped])
        self.assertEqual(stats['rows'], 2)
        self.assertFalse(any(stats['changed'].values()))
        self.assertEqual(stats['max_unit_score_radius'], 0.)

    def test_position_not_key(self):
        trials = [block((b'b', 4, 2)), block((b'a', 4, 3))]
        stats = compare(self.ref, trials)
        self.assertEqual(stats['changed']['amplitude_only'], 1)
        self.assertEqual(stats['changed']['support'], 1)
        self.assertEqual(stats['max_unit_score_radius'], 3.)

    def test_tap_does_not_mean_posting(self):
        other = block((b'a', 1, 2))
        other.traces[b'a']['backbone'] = 0
        stats = compare(self.ref, [other])
        self.assertEqual(stats['changed']['backbone'], 1)
        self.assertEqual(sum(stats['changed'].values()), 1)
        self.assertEqual(stats['max_unit_score_radius'], 0.)

    def test_prefix_preserves_offsets(self):
        base = self.ref.prefix(2)
        self.assertEqual(list(base.csr['ptr']), [0, 1, 2])
        ref = block((b'a', 1, 2), (b'b', 4, 1.5), (b'x', 1, 7))
        stats = compare(self.ref, [ref.prefix(2)])
        self.assertEqual(stats['max_abs'], 1.5)
        self.assertEqual(stats['max_relative'], .5)
        self.assertEqual(stats['changed_rows'], [dict(length=0, keys=1)])
        self.assertEqual(len(stats['delta_sha256']), 64)
        for n in (0, 4):
            with self.assertRaises(ValueError):
                self.ref.prefix(n)

    def test_cache_hit_moves_unrelated_input(self):
        tokens = [bytes([i]) for i in range(9)]

        def encode(rows):
            keys = np.tile(np.arange(192, dtype=np.int32), (len(rows), 1))
            values = np.ones_like(keys, dtype=np.float32)
            if tokens[7] not in rows and tokens[3] in rows:
                values[rows.index(tokens[3]), :4] = 1.5
            return dict(keys=keys, weights=values)

        changes = cache_effect(tokens, encode)['changes_by_hit']
        self.assertEqual(changes['8'], [dict(position=4, keys=4, support=False, max_abs=.5)])
        self.assertEqual(changes['9'], [])
        with self.assertRaises(ValueError):
            cache_effect(tokens[:8] + tokens[:1], encode)

    def test_bad_reference_alias(self):
        self.ref.csr['weights'][-1] = 8.
        with self.assertRaisesRegex(ValueError, 'Intra-shard'):
            compare(self.ref, [block((b'a', 1, 2))])

    def test_unmatched_row(self):
        for other in ([], [block((b'x', 1, 2))], [block((b'a', 1, 2))] * 2):
            with self.assertRaises(ValueError):
                compare(self.ref, other)
