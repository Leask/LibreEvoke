"""No model, real queries, assessments or retrieval archives."""

import unittest

import numpy as np

from l3_graded import evaluate
from l3_stream import ATOMS, TILE, Semantic
from test_l3_lex_score import fixture, scalar


ORDER = '3' * 64


def shard(start, data):
    rows, keys = np.nonzero(data)
    ptr = np.r_[0, np.bincount(rows, minlength=len(data)).cumsum()]
    return start, ptr, keys, data[rows, keys]


def stream(x, cuts=()):
    bounds = (0, *cuts, len(x))
    return Semantic((shard(i, x[i:j]) for i, j in zip(bounds, bounds[1:])), len(x), order=ORDER)


class Readout(unittest.TestCase):
    def test_sparse_and_hybrid(self):
        rng = np.random.default_rng(33019)
        x = rng.integers(0, 7, (193, 99)).astype(np.float16) / 32
        x[:, 0] = 1.
        x[:, 1] = 0.
        x[9] = x[5]
        x[12, 6] = np.finfo(np.float16).smallest_subnormal
        x[15, 4] = np.finfo(np.float16).max
        m = stream(x, (1, 7, 16, 70))
        np.testing.assert_array_equal(m.frequencies()[:99], (x != 0).sum(0))
        self.assertFalse(any(t.flags.writeable for t in m.tiles[0]))
        texts = ['z y y' if i % 7 else 'b z z' for i in range(len(x))]
        lex = fixture(texts)
        for _ in range(16):
            keys = np.sort(rng.choice(99, size=64, replace=False))
            weights = rng.uniform(.25, 2., len(keys))
            y = np.zeros(len(x))
            for k, v in zip(keys, weights, strict=True):
                y += x[:, k].astype(float) * v
            expected, work = scalar(texts, ('b', 'z'), .013, y)
            out = m.hybrid(keys, weights, lex, ['z', 'b', 'z'], .013, lexical_order=ORDER)
            np.testing.assert_array_equal(out.scores, expected)
            self.assertEqual(out.semantic_visits, np.count_nonzero(x[:, keys]))
            self.assertEqual(out.lexical_visits, work)

    def test_cutoff_across_tiles(self):
        n = TILE + 9
        x = np.zeros((n, 2), np.float16)
        x[:, 0] = 1.
        x[:8, 0] = 2.
        x[-1] = (0., 1.)
        x[-2] = (0., 1.)
        m = stream(x, (17, TILE - 1))
        # With no other text, the rare hit is n times the average length.
        empty = [''] * (n - 1) + ['needle']
        weak = m.hybrid([0], [1.], fixture(empty), ['needle'], 1., lexical_order=ORDER)
        self.assertLess(weak.scores[-1], 1.)
        np.testing.assert_array_equal(weak.scores, scalar(empty, ('needle',), 1., x[:, 0].astype(float))[0])
        words = ['hay'] * (n - 1) + ['needle']
        r = m.hybrid([0], [1.], fixture(words), ['needle'], 1., lexical_order=ORDER)
        self.assertEqual((r.semantic_visits, r.lexical_visits), (n - 2, 1))
        self.assertEqual(r.scores.argmax(), n - 1)
        rows = [TILE, 9, n - 1, n - 2]
        grades = [3, 2, 2, 3]
        blocks = ((a, r.scores[a:a + TILE]) for a in range(0, n, TILE))
        observed = evaluate(blocks, n, rows, grades, sparse=True)
        baseline, _ = scalar(words, ('needle',), 1., x[:, 0].astype(float))
        np.testing.assert_array_equal(r.scores, baseline)
        self.assertEqual(observed, evaluate([(0, baseline)], n, rows, grades, sparse=True))
        self.assertEqual(observed['eligible'], n - 1)
        # Eight unjudged rivals leave exactly one tied slot after the lexical winner.
        self.assertAlmostEqual(observed['judged10'], (1 + 2 / (n - 10)) / 10)

    def test_joint_winner_outside_both_top_hundreds(self):
        # Keep all lengths at two, with disjoint single-channel specialists.
        texts = ['b b'] * 100 + ['a a'] * 100 + ['a b']
        docs = np.zeros((201, 2), dtype=np.float16)
        docs[:100, 0] = docs[100:200, 1] = 1.
        docs[-1, 0] = .75
        m, lex = stream(docs, (32, 160)), fixture(texts)
        hybrid = m.hybrid([0], [1.], lex, ['a'], 1., lexical_order=ORDER)
        for scores in (m.score([0], [1.]).scores, lex.score(['a'], 1.).scores):
            self.assertEqual(np.count_nonzero(scores > scores[-1]), 100)
            self.assertEqual(evaluate([(0, scores)], 201, [200], [3], sparse=True)['recall100'], 0.)
        self.assertEqual((hybrid.semantic_visits, hybrid.lexical_visits), (101, 101))
        self.assertTrue((hybrid.scores[-1] > hybrid.scores[:-1]).all())
        result = evaluate([(0, hybrid.scores)], 201, [200], [3], sparse=True)
        self.assertEqual((result['ndcg10'], result['recall100']), (1., 1.))

    def test_query_precision(self):
        x = np.array([[1., 0.], [1., 1.]], np.float16)
        r = stream(x).score([0, 1], [1., 2. ** -30])
        self.assertEqual(r.scores.tolist(), [1., 1. + 2. ** -30])
        self.assertEqual(len(set(r.scores.astype(np.float32))), 1)

    def test_positive_hit_cannot_underflow(self):
        m = stream(np.array([[2. ** -24], [.5]]))
        with self.assertRaisesRegex(ValueError, 'Query weights'):
            m.score([0], [2. ** -1074])
        self.assertEqual(m.score([0], [2. ** -998]).scores[0], np.finfo(float).tiny)

    def test_reused_buffer(self):
        def source():
            atom = np.array([0], np.int32)
            weight = np.array([1.], np.float16)
            yield 0, np.array([0, 1]), atom, weight
            atom[0], weight[0] = ATOMS - 1, 4.
            yield 1, np.array([0, 1]), atom, weight

        m = Semantic(source(), 2, order=ORDER)
        np.testing.assert_array_equal(m.score([0, ATOMS - 1], [1., 2.]).scores, [1., 8.])
        self.assertEqual(m.score([1], [1.]).semantic_visits, 0)

    def test_exact_tile_and_tail(self):
        x = np.ones((TILE * 2 + 2, 1), np.float16)
        for i, n in enumerate([TILE, TILE + 1, TILE * 2 + 2], 1):
            m = stream(x[:n], tuple(range(253, n, TILE)))
            self.assertEqual(len(m.tiles), i)
            self.assertEqual(m.score([0], [2.]).semantic_visits, n)
            np.testing.assert_array_equal(m.score([0], [2.]).scores, np.full(n, 2.))

    def test_reject_bad_support(self):
        for row in [
            (0, [0, 0], [], []), (0, [0, 2], [1, 1], [1., 1.]),
            (0, [0, 2], [9, 1], [1., 1.]), (0, [0, 1], [ATOMS], [1.]),
            (0, [0, 1], [-1], [1.]), (0, [0, 193], range(193), [1.] * 193),
            (0, [0, 3], [1, 2], [1., 2.]), (0, [1, 2], [1, 2], [1., 2.]),
            (0, [0, 2, 1], [1], [1.]), (0, [0, 2], [1, 2], [1.]),
            *((0, [0, 1], [1], [v]) for v in (1.0001, np.nan, np.inf, 0., -.01, 65505.))
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                Semantic([(row[0], *map(np.asarray, row[1:]))], 1, order=ORDER)
        for keys in ([], [-1], [ATOMS], [0, 0], [2, 1], np.arange(65), [.1]):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                stream(np.ones((1, 1))).score(keys, np.ones(len(keys)))
        for v in ([], [0.], [np.inf], [np.nan], [1., 2.]):
            with self.assertRaises(ValueError):
                stream(np.ones((1, 1))).score([0], v)

    def test_reject_population(self):
        x = np.ones((2, 1))
        for starts, n in [([2], 2), ([0, 3], 4), ([0, 1], 4), ([0], 3), ([0], 1), ([], 1)]:
            with self.assertRaises(ValueError):
                Semantic((shard(i, x) for i in starts), n, order=ORDER)
        m = stream(x)
        for texts, order in [(['a'], ORDER), (['a', 'b'], '4' * 64)]:
            with self.assertRaises(ValueError):
                m.hybrid([0], [1.], fixture(texts), ['a'], 1., lexical_order=order)


if __name__ == '__main__':
    unittest.main()
