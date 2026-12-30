"""No real queries, fits, or corpus. Compare against independent full reads."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from l3_graded import evaluate, readout
from l3_stream import TILE
from l3_train_readout import blocks, cutoff, merge, project, summarize
from test_l3_lex_score import fixture
from test_l3_stream import ORDER, stream


def reference(idx, lex, keys, q, terms, alpha):
    for weights in q:
        v = idx.hybrid(keys, weights, lex, terms, alpha, lexical_order=ORDER)
        yield v.scores, v.semantic_visits, v.lexical_visits
    sae = idx.score(keys, q[0])
    yield sae.scores, sae.semantic_visits, 0
    bm = lex.score(terms, 1.)
    yield bm.scores, 0, bm.full_visits


class Exhaustive(TestCase):
    def check(self, x, texts, keys, q, terms, alpha, ids, grades):
        n = len(texts)
        idx, lex = stream(x, tuple(range(TILE, n, TILE))), fixture(texts)
        data = list(blocks(idx, keys, q, lex, terms, alpha, lexical_order=ORDER))
        scores = np.vstack([b[1] for b in data])
        with patch('l3_train_readout.readout', wraps=readout) as reader:
            rows = summarize(data, n, ids, grades)
        self.assertEqual(len(rows), len(q) + 2)
        arms = reference(idx, lex, keys, q, terms, alpha)
        for j, (ref, sem, work) in enumerate(arms):
            self.assertEqual(scores[:, j].tobytes(), ref.tobytes())
            observed = reader.call_args_list[j].args[2]
            np.testing.assert_array_equal(observed, ref[np.sort(ids)])
            expected = evaluate([(0, ref)], n, ids, grades, sparse=True)
            self.assertEqual(rows[j]['semantic_visits'], sem)
            self.assertEqual(rows[j]['lexical_visits'], work)
            self.assertEqual({k: rows[j][k] for k in expected}, expected)
            head = np.sort(ref[ref > 0])[::-1]
            for cut, pair in rows[j]['ties'].items():
                k = int(cut)
                count = 0, 0
                if k <= len(head):
                    z = head[k - 1]
                    count = int((ref == z).sum()), int(k - (ref > z).sum())
                self.assertEqual(pair, count)
        return rows

    def test_all_heads(self):
        rng = np.random.default_rng(34011)
        for n in (2, 15, 1000, 1143):
            x = rng.uniform(0, 1, size=(n, 99)).astype('f2')
            x[x < .55] = 0
            x[:, 0] = 1.
            x[:, 5] = 0.
            x[0, 8] = np.finfo(np.float16).smallest_subnormal
            x[-1, 9] = np.finfo(np.float16).max
            text = ['a z b b' if i % 3 else 'a c' for i in range(n)]
            keys = np.sort(rng.choice(99, size=64, replace=False))
            q = rng.uniform(.02, 1., size=(43, 64))
            ids = rng.choice(n, size=min(n, 14), replace=False)
            grade = rng.integers(0, 4, size=len(ids))
            self.check(x, text, keys, q, ('b', 'b', 'oov', 'a'), .123, ids, grade)

    def test_across_cutoff_and_unjudged_tie(self):
        n = 4 * TILE + 13
        x = np.ones((n, 2), np.float16)
        x[-1, 0] = 2
        rows = self.check(x, ['a'] * n, [0], np.ones((2, 1)), ('a',),
                          1., [n - 1, 27, 200], [0, 3, 1])
        self.assertEqual(rows[0]['ties']['10'], (n - 1, 9))
        self.assertEqual(rows[-1]['ties']['1000'], (n, 1000))

    def test_no_positive_and_no_useful(self):
        rows = self.check(np.ones((22, 1), np.float16), ['z'] * 22, [3],
                          np.ones((1, 1)), ('missing',), .002, [7], [0])
        self.assertTrue(all(row['no_useful'] and row['no_gain'] for row in rows))
        self.assertTrue(all(row['eligible'] == 0 for row in rows))

    def test_joint_only(self):
        x = np.zeros((201, 2), np.float16)
        x[:100, 0] = x[100:200, 1] = 1.
        x[-1, 0] = .75
        text = ['b b'] * 100 + ['a a'] * 100 + ['a b']
        results = self.check(x, text, [0], np.ones((1, 1)), ('a',), 1., [200], [3])
        self.assertEqual([r['recall100'] for r in results], [1., 0., 0.])
        self.assertEqual(results[0]['ndcg10'], 1.)

    def test_order_preserves_last_bit(self):
        rows = self.check(np.ones((2, 1), np.float16), ['a b', 'c d'], [0],
                          np.ones((1, 1)), ('a', 'b'), 2. ** -53, [0], [3])
        self.assertLess(rows[0]['ndcg10'], 1.)
        self.assertEqual(rows[-1]['ndcg10'], 1.)

    def test_low_precision_parameter(self):
        for alpha in (np.float16(.0031), np.float32(.0031)):
            self.check(np.ones((3, 1), np.float16), ['a a', 'a b', 'z'], [0],
                       np.ones((1, 1)), ('a', 'b'), alpha, [2, 0], [0, 3])

    def test_disjoint_frontiers(self):
        data = np.zeros((3000, 4), np.float64)
        data[:, :3] = .25
        data[:1000, 0] = data[-1000:, 1] = 1.
        rows = summarize([(0, data, 3000, 0)], 3000, [2999], [3])
        self.assertEqual(rows[0]['recall1000'], 0.)
        self.assertEqual(rows[1]['recall1000'], 1.)

    def test_spill_when_bound_rises_then_remains(self):
        head, tail = np.empty(0), 0
        for size, value, expected in [(1000, 1, 0), (320, 1, 320), (950, 2, 1270),
                                      (50, 2, 0), (423, 2, 423), (230, 1, 423)]:
            head, tail = merge(head, tail, np.full(size, float(value)))
            self.assertEqual(tail, expected)
        self.assertEqual(cutoff(np.sort(head)[::-1], tail, 100), (1423, 100))

    def test_bad_input(self):
        idx = stream(np.full((3, 1), 2., dtype=np.float16))
        lex = fixture(['w', 'q', 'z'])
        with self.assertRaises(ValueError):
            list(blocks(idx, [0], np.ones((1, 1)), lex, (), 1., lexical_order='0' * 64))
        for val in (0., np.finfo(float).max, np.nan):
            with self.assertRaises(ValueError), np.errstate(over='ignore'):
                list(blocks(idx, [0], np.array([[val]]), lex, (), 1., lexical_order=ORDER))
        for b in ([], [(1, np.ones((2, 3)), 2, 1)], [(0, np.ones((2, 3)), 2, 1)]):
            with self.assertRaises(ValueError):
                summarize(b, 3, [0], [2])

    def test_inactive_slots_and_center(self):
        x = np.eye(128)[:3]
        x[1] = 0
        heads = np.zeros((2, 128, 128))
        heads[1, 0, 0] = .25
        heads[1, 2, 2] = -.25
        view = project([3, 7, 9], [1., 0., 3.], x, x, heads)
        np.testing.assert_array_equal(view.keys, [3, 9])
        np.testing.assert_array_equal(view.weights, [[1, 3], [1, 3], [1.375, 2.625]])
        np.testing.assert_array_equal(view.transport, [0., 0., .375 / 4])
        np.testing.assert_allclose(view.relative_l2[-1], .375 * np.sqrt(2 / 10))
        with self.assertRaises(ValueError):
            project([3, 7, 9], [1., 0., 3.], x, x, heads * 4.)

    def test_extreme_frozen_masses(self):
        x = np.eye(128)[:64]
        matrix = np.diag(np.linspace(-.25, .25, 128))[None]
        tiny = np.finfo(np.float16).smallest_subnormal
        for w in (np.full(64, tiny), np.full(64, 65504.), np.r_[tiny, np.full(63, 65504.)]):
            view = project(np.arange(64), w, x, x, matrix)
            self.assertTrue(np.isfinite(view.relative_l2).all())
            self.assertTrue(np.all(view.weights > 0))
        for w in (np.full(64, 1e-200), np.full(64, .1)):
            with self.assertRaises(ValueError):
                project(np.arange(64), w, x, x, matrix)
