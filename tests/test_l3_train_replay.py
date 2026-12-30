"""Tests with no real training inputs or model loading."""

from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

from l3_train_corpus import bind
from l3_train_replay import Replay, centered, marked, prior_codes
from l3_visibility import payload


def tok(i):
    return payload([i], 'document')


def part(tokens, keys, weights, fresh, reused=0):
    ptr = np.arange(len(tokens) + 1, dtype='<i4')
    meta = dict(count=len(tokens), tokens=bind(tokens), postings=len(tokens),
                fresh=fresh, reused=reused)
    return meta, tokens, ptr, np.array(keys, '<u2'), np.array(weights, '<f2')


def totals(n, duplicates, fresh, hits=0):
    return (dict(records=n, duplicates=duplicates, raw_tokens=0, lost_tokens=0, truncated=0),
            dict(restored=int(hits > 0), docs=n, encoded=fresh, reused=hits, postings=n))


class Identity(unittest.TestCase):
    def setUp(self):
        self.k = np.arange(192, dtype='<i4')[None, :]
        self.v = np.zeros((1, 192), dtype='<f4')
        self.v[0, 4] = .5
        self.prior = prior_codes([tok(1)], self.k, self.v)

    def test_reserved(self):
        for data in (payload([1], 'query'), tok(1)[:-1], b''):
            with self.assertRaises(ValueError):
                prior_codes([data], self.k, self.v)
        self.v[0, 0] = 1.e-8
        with self.assertRaises(ValueError):
            prior_codes([tok(1)], self.k, self.v)

    def test_coverage(self):
        r = Replay(self.prior)
        tokens = [tok(2), tok(1), tok(2), tok(1)]
        r.accept(*part(tokens, [3, 4, 3, 4], [.25, .5, .25, .5], 1, 2))
        result = r.finish(*totals(4, 2, 1, 2))
        self.assertEqual(result['restored'], 1)
        self.assertEqual(result['local_aliases'], 1)
        self.assertFalse(result['needs_review'])
        with self.assertRaises(ValueError):
            Replay(self.prior).finish(*totals(0, 0, 0))

    def test_corrupt_cache(self):
        for k, v in ((3, .5), (4, .25)):
            with self.assertRaisesRegex(ValueError, 'Prior code'):
                Replay(self.prior).accept(*part([tok(1)], [k], [v], 0, 1))
        with self.assertRaisesRegex(ValueError, 'Intra-shard'):
            Replay({}).accept(*part([tok(4)] * 2, [4, 4], [.5, .25], 1))

    def test_drift_is_not_reuse(self):
        r = Replay({})
        for key, value in ((0, .5), (0, .25), (1, .5), (0, .5)):
            r.accept(*part([tok(2)], [key], [value], 1))
        out = r.finish(*totals(4, 3, 4))
        self.assertEqual((out['support_drift'], out['amplitude_drift']), (1, 1))
        self.assertTrue(out['needs_review'])

    def test_reject_wrong_counts(self):
        for changes in (dict(tokens=bind([tok(3)])), dict(reused=1), dict(fresh=0)):
            data = part([tok(2)], [4], [.5], 1)
            data[0].update(changes)
            with self.assertRaisesRegex(ValueError, 'Replay identity'):
                Replay({}).accept(*data)
        with self.assertRaisesRegex(ValueError, 'Coordinate'):
            Replay({}).accept(dict(count=1, postings=2), [tok(2)], np.array([0, 2]),
                              np.array([7, 7]), np.ones(2))

    def test_role_and_truncation(self):
        counts = Counter()
        docs = [[i] * 511 for i in range(50)]
        with patch('l3_train_replay.raw_inputs', side_effect=lambda _, x: x), \
                patch('l3_train_replay.witness') as check:
            cache = {payload(docs[37], 'document'): None}
            actual = list(marked(None, enumerate(docs), cache, counts))
            self.assertEqual(actual, [payload(ids, 'document') for ids in docs])
            self.assertEqual(check.call_count, 3)
            self.assertEqual(counts, Counter(raw_tokens=25550, lost_tokens=100, truncated=50))
            with self.assertRaises(ValueError):
                list(marked(None, enumerate(docs, 1), cache, counts))


class Frequency(unittest.TestCase):
    def test_population_identity(self):
        x = np.zeros((200, 7))
        x[0, 1] = 3.
        x[:2, 2] = 4.
        x[:20, 3] = 1.
        x[:100, 4] = 2.
        x[:, 5] = 2.
        x[:, 6] = [1., 3.] * 100
        counts = np.count_nonzero(x, axis=0)
        stats = centered(counts, x.sum(0), (x ** 2).sum(0), len(x))
        groups = [[0], [1], [2], [3], [4, 5, 6]]
        for group, record in zip(groups, stats.values(), strict=True):
            z = x[:, group]
            expected = np.square(z[:, None] - z[None, :]).sum(2).mean() / 2.
            self.assertAlmostEqual(record['variance'], expected)
            self.assertEqual(record['atoms'], len(group))
            self.assertEqual(record['postings'], int(np.count_nonzero(z)))
        self.assertEqual(stats['majority']['presence'], 1.)
        self.assertEqual(stats['majority']['amplitude'], 1.)
        self.assertEqual(stats['rare']['amplitude'], 0.)

    def test_invalid_moments(self):
        with self.assertRaises(ValueError):
            centered(np.array([1]), np.array([4.]), np.array([1.]), 1)
