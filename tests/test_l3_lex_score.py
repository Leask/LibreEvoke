"""Synthetic whole-corpus, lexical offset and tie checks. No real scores."""

from collections import Counter
from hashlib import sha256
from itertools import product
from math import log
import unittest

import numpy as np
from scipy import sparse

from l3_blind_inputs import present
from l3_graded import evaluate
from l3_lex_score import Lexical
from l3_reference_crosscheck import rebuild


def fixture(docs):
    vocab = list(dict.fromkeys(t for s in docs for t in s.split()))
    counts = [Counter(s.split()) for s in docs]
    counts = np.array([[row[t] for t in vocab] for row in counts], dtype=np.int32)
    lengths = counts.sum(axis=1, dtype=np.int32)
    keys = np.array([sha256(t.encode()).digest() for t in vocab], dtype='V32')
    return Lexical(sparse.csc_matrix(counts), lengths, keys)


def scalar(docs, query, scale, seed):
    rows = [s.split() for s in docs]
    n = len(rows)
    average = sum(map(len, rows)) / n
    words = dict.fromkeys(t for row in rows for t in row if t in query)
    totals = seed.tolist()
    visits = 0
    for t in words:
        df = sum(t in row for row in rows)
        weight = float(np.float32(log((n + 1) / (df + .5)))) * scale
        for i, row in enumerate(rows):
            if tf := row.count(t):
                visits += 1
                length = 1.2 * (.25 + .75 * len(row) / average)
                totals[i] += weight * float(np.float16(2.2 * tf / (length + tf)))
    return totals, visits


DOCS = ('a a', 'c b', 'd c b', 'b', '', 'c d d', 'a', 'e', 'd', 'a b d', 'e e')
BIND = dict(zip((b'p', b'd', b'x', b'a', b'y'), (0, 3, 9, 5, 4), strict=True))
QUERY = ('a', 'a', 'd', 'b', 'missing')


class Scores(unittest.TestCase):
    def test_scalar_and_gather(self):
        rng = np.random.default_rng(31001)
        for _ in range(64):
            docs = ['x y x', 'x y x', '']
            for _ in range(27):
                docs.append(' '.join(map(str, rng.integers(0, 20, size=rng.integers(30)))))
            index = fixture(docs)
            terms = [*QUERY, 'x', 'x', *map(str, rng.integers(0, 30, size=10))]
            base = rng.random(len(docs))
            scale = float(rng.random())
            expected, cost = scalar(docs, terms, scale, base)
            result = index.score(reversed(terms), scale, initial=base)
            np.testing.assert_array_equal(result.scores, expected)
            self.assertEqual(result.full_visits, cost)
            ids = rng.choice(len(docs), size=5, replace=False)
            subset = index.score(terms, scale, positions=ids, initial=base[ids])
            np.testing.assert_array_equal(subset.scores, result.scores[ids])
            self.assertEqual(subset.full_visits, cost)

    def test_slate_normalization_flips_the_winner(self):
        local = ['a', 'b', 'a', 'a', 'c']
        full = local + ['b'] * 6
        terms = ('a', 'b')
        x = fixture(local).score(terms, 1.).scores
        y = fixture(full).score(terms, 1., positions=list(range(5))).scores
        self.assertLess(x[0], x[1])
        self.assertGreater(y[0], y[1])
        np.testing.assert_array_equal(y, fixture(full).score(terms, 1.).scores[:5])

    def test_ordered_reference_not_two_subtotals(self):
        # Each term separately rounds away at 1.0. Their sum does not.
        docs = ('a b', 'c d')
        index = fixture(docs)
        scale = 2. ** -53
        base = np.ones(2)
        full = index.score(['a', 'b'], scale, initial=base)
        ref = rebuild(sparse.csr_matrix([[1., 1.], [1., 0.], [1., 0.]]),
                      np.arange(3), np.array([1., *([float(np.float32(log(2))) * scale] * 2)]),
                      np.ones(1), np.ones(1))
        np.testing.assert_array_equal(full.scores, ref['Hybrid'])
        np.testing.assert_array_equal(base, full.scores)
        wrong = base + index.score(['a', 'b'], scale).scores
        self.assertGreater(wrong[0], wrong[1])
        for score, expected in ((full.scores, .5 * (1. + 1. / np.log2(3.))), (wrong, 1.)):
            read = evaluate([(0, score)], 2, [0], [3], sparse=True)
            self.assertAlmostEqual(read['ndcg10'], expected)

    def test_zero_and_large_unknown_tie(self):
        index = fixture(['same'] * 1202 + [''])
        scores = index.score(['same'] * 3, 1.).scores
        read = evaluate([(0, scores[:1133]), (1133, scores[1133:])],
                        len(scores), [1201, 1202], [3, 2], sparse=True)
        self.assertEqual(read['eligible'], 1202)
        for k in (50, 100, 1000):
            self.assertAlmostEqual(read['recall' + str(k)], k / 1202 / 2)

    def test_keys(self):
        index = fixture(('a a', 'a'))
        for q in ([], ['absent']):
            out = index.score(q, 1.)
            self.assertEqual(out.full_visits, 0)
            self.assertFalse(np.any(out.scores))
        self.assertTrue(np.all(index.score(['a'], 1.).scores > 0))
        self.assertEqual(index.score(['a', 'a'], 1.).full_visits, 2)
        # A fixed-width digest may have embedded or final NUL bytes.
        name = next(str(i) for i in range(5000) if sha256(str(i).encode()).digest()[-1] == 0)
        self.assertEqual(fixture((name, 'z')).score([name], 1.).full_visits, 1)

    def test_all_presentations(self):
        index = fixture(DOCS)
        whole = index.score(QUERY, .7).scores
        docs = tuple(BIND)
        for flips in product((False, True), repeat=3):
            base = present(b'q', docs, (1, -1), flips, (True, False))
            expected = whole[[BIND[k] for k in base.documents]]
            for swap, a, b in product((False, True), repeat=3):
                pairs = [(docs[:2], 1), (docs[2:4], -1)]
                for i, reverse in enumerate((a, b)):
                    if reverse:
                        pair, sign = pairs[i]
                        pairs[i] = (pair[::-1], -sign)
                if swap:
                    pairs.reverse()
                source = (*pairs[0][0], *pairs[1][0], docs[-1])
                for hidden in (-1, 1):
                    signs = [p[1] for p in pairs]
                    which = next(i for i, p in enumerate(pairs)
                                 if set(p[0]) == set(base.documents[2:4]))
                    signs[which] *= hidden
                    view = present(b'q', source, tuple(signs), flips, (True, False))
                    self.assertEqual(base, view)
                    offsets = index.offsets(view, b'q', QUERY, BIND, .7)
                    np.testing.assert_array_equal(expected, offsets)

    def test_invalid(self):
        index = fixture(DOCS)
        for ids in ([1, 1], [1., 2.], [-1], [len(DOCS)], [False], []):
            with self.assertRaises(ValueError):
                index.score(QUERY, 1., positions=ids)
        for weight in (0., -1., np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                index.score(QUERY, weight)
        for terms in ('a', [''], [None], ['a\0b']):
            with self.assertRaises(ValueError):
                index.score(terms, 1.)
        view = present(b'q', tuple(BIND), (1, -1), (True,) * 3, (False,) * 2)
        for q, mapping in [(b'other', BIND), (b'q', {}), (b'q', {**BIND, b'y': 0})]:
            with self.assertRaises(ValueError):
                index.offsets(view, q, QUERY, mapping, 1.)


if __name__ == '__main__':
    unittest.main()
