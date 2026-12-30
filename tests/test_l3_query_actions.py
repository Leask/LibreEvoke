import itertools
import unittest

import numpy as np
from scipy import sparse

from l3_graded import evaluate
from l3_query_actions import contrasts, menu, replay


def brute(options, post, lex, ids, grades):
    """Score directly in dictionary order, never screening opponents."""
    for w in options.weights:
        q = dict(zip(options.keys, w, strict=True))
        q.update(lex)
        scores = np.zeros(post.shape[1])
        for key in range(post.shape[0]):
            scores += post[key] * q.get(key, 0.)
        stats = evaluate([(0, scores)], len(scores), ids, grades, sparse=True)
        stats.pop('eligible')
        yield scores[ids], stats


class QueryActionsTest(unittest.TestCase):
    def compare(self, matrix, options, lexical, ids, grades):
        actual = list(replay(options, lexical, sparse.csr_matrix(matrix), ids, grades))
        expected = brute(options, matrix, lexical, ids, grades)
        for (seen, metrics, _), (wanted, reference) in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(seen, wanted)
            self.assertEqual(metrics, reference)
        return actual

    def test_legal_support_not_additive_veto(self):
        for funded in (False, True):
            p = np.zeros((5, 32))
            p[0, 11:13] = .01
            p[1, 13:16] = .01
            p[2:4, 0] = 1.
            p[2, 17:20 if funded else 18] = .01
            p[4, 1:11] = 1.5
            m = menu([0, 1, 2, 3], [1., 1., .5, .5], (p[:4] > 0).sum(1), cap=2)
            result = self.compare(p, m, {4: 1.}, [0, 1], [3, 0])
            self.assertTrue(all(r['ndcg10'] == 0. for _, r, _ in result[:-1]))
            self.assertEqual(result[-1][1]['ndcg10'], 1.)
            self.assertEqual(m.moves[-1], ((0, 1), (2, 3)))
            self.assertEqual(m.work[-1], 5 if funded else 3)
            self.assertEqual(len(m.moves), 4 if funded else 6)
            test = contrasts(m, [row[1]['ndcg10'] for row in result])
            last = len(m.moves) - 1
            self.assertEqual(test.direct, {} if funded else {last: 1.})
            self.assertEqual(test.unresolved, (last,) if funded else ())

    def test_same_costly_swap_different_partners(self):
        p = np.zeros((6, 20))
        p[0, 11:13] = .125
        p[1:3, 13:16] = .125
        p[3:5, 0] = 1.
        p[3, 16:19] = .125
        p[5, 1:11] = 4.5
        opts = menu(np.arange(5), [3., 2., 1., .8, .6], (p[:5] > 0).sum(1), cap=3)
        results = self.compare(p, opts, {5: 1.}, [0, 1], [3, 0])
        scores = contrasts(opts, [row[0][0] for row in results])
        ranks = contrasts(opts, [row[1]['ndcg10'] for row in results])
        a, b, c = (opts.moves.index((old, (3, 4))) for old in [(0, 1), (0, 2), (1, 2)])
        self.assertEqual(scores.funded, {a: 0., b: 0.})
        self.assertEqual(ranks.funded, {a: 1., b: -1.})
        self.assertEqual(ranks.unresolved, (c,))
        self.assertEqual(scores.unresolved, (c,))
        self.assertEqual([opts.work[i] for i in (a, b)], [8, 8])
        self.assertNotIn(((0,), (3,)), opts.moves)

    def test_contrasts_against_linear_solve(self):
        rng = np.random.default_rng(31015)
        for _ in range(40):
            opts = menu(rng.permutation(7), rng.random(7), rng.integers(0, 8, 7), cap=4)
            basis = np.zeros((len(opts.moves), 49))
            doubles = set()
            for i, (old, new) in enumerate(opts.moves):
                for a, b in zip(old, new, strict=True):
                    basis[i, 7 * a + b] = 1.
                if len(old) == 2:
                    doubles.add(i)
            for values in [basis @ rng.normal(size=49) + 3., rng.normal(size=len(basis))]:
                delta = values - values[0]
                fit = np.linalg.lstsq(basis, delta, rcond=None)[0]
                additive = np.max(np.abs(basis @ fit - delta)) < 1e-10
                both, funded, unknown = contrasts(opts, values)
                self.assertEqual(set(both) | set(funded) | set(unknown), doubles)
                self.assertEqual(len(both) + len(funded) + len(unknown), len(doubles))
                errors = [*both.values(), *funded.values()]
                self.assertEqual(additive, all(abs(e) < 1e-10 for e in errors))
        for bad in ([np.nan], [np.inf], [], [[1.]]):
            with self.assertRaisesRegex(ValueError, 'Action values'):
                contrasts(menu([0], [1.], [1]), bad)

    def test_new_unjudged_rival_cancels_gain(self):
        for k in (10, 100, 1000):
            p = np.zeros((3, 2 * k + 10))
            p[0, -2:] = .125
            p[1, 0] = 2.
            p[1, k + 1] = 3.
            p[2, 1:k] = 4.
            p[2, k] = 1.
            p[2, k + 2:] = .01
            opts = menu([0, 1], [1., .9], [2, 2], cap=1)
            result = self.compare(p, opts, {2: 1.}, [0, k], [3, 0])
            self.assertEqual(result[1][0][0], 2.)
            metric = 'ndcg10' if k == 10 else 'recall' + str(k)
            self.assertEqual(result[1][1][metric], 0.)
            self.assertEqual(np.count_nonzero(p[2] > 2.), k - 1)
            if k == 1000:
                self.assertLess(result[1][2], p.shape[1])

    def test_ties_and_outside_judgments(self):
        p = np.zeros((4, 3117))
        p[0, :1800] = 1.
        p[1, :1200] = .5
        p[2, 1200:1800] = .5
        p[3, 2000] = .1
        opts = menu([0, 1, 2], [1., 1., .5], [1800, 1200, 600], cap=2, band=1)
        results = self.compare(p, opts, {3: 1.}, [3, 1300, 2000, 3000], [3, 2, 3, 0])
        self.assertEqual(results[0][2], 1802)
        self.assertEqual(results[1][0][-2:].tolist(), [.1, 0.])
        self.assertAlmostEqual(results[0][1]['recall100'], 100 / 1200 / 3)

    def test_nonassociative_lexical_sum_and_empty_offers(self):
        p = np.array([[2.**53, 2.**53], [1., 2.], [1., 0.]])
        m = menu([0], [1.], [2])
        self.assertEqual(len(m.moves), 1)
        out = self.compare(p, m, {2: 1., 1: 1.}, [0, 1], [3, 0])
        self.assertEqual(out[0][0][0], 2.**53)
        self.assertEqual(out[0][0][1], 2.**53 + 2.)

    def test_complete_small_menus(self):
        rng = np.random.default_rng(31014)
        for _ in range(36):
            n = int(rng.integers(2, 8))
            k = int(rng.integers(1, n + 1))
            keys = rng.permutation(n)
            native = rng.integers(1, 5, n).astype(float)
            docs = int(rng.choice([7, 23, 1201]))
            p = rng.choice([0., .1, .3, 1.], (n + 1, docs))
            p[int(rng.integers(n))] = 0.
            df = (p[keys] > 0).sum(1)
            opts = menu(keys, native, df, cap=k)
            first = set(sorted(range(n), key=lambda i: (-native[i], keys[i]))[:k])
            legal = set()
            for pick in itertools.combinations(range(n), k):
                adds = set(pick) - first
                if len(adds) <= 2 and all(df[i] for i in adds) and sum(df[list(pick)]) <= sum(df[list(first)]):
                    legal.add(pick)
            self.assertEqual(legal, {tuple(np.flatnonzero(w)) for w in opts.weights})
            self.assertEqual(len(opts.moves), len(legal))
            for w, work in zip(opts.weights, opts.work, strict=True):
                self.assertEqual(sorted(w[w > 0]), sorted(native[list(first)]))
                self.assertEqual(work, sum(df[w > 0]))
            self.compare(p, opts, {n: .75}, [0, 1, 2, 3], [3, 2, 1, 0])

    def test_q64_and_no_fake_swaps(self):
        opts = menu(np.arange(128)[::-1], np.ones(128), np.full(128, 15))
        self.assertEqual(len(opts.moves), 849)
        self.assertEqual(set(opts.keys[opts.weights[0] > 0]), set(range(64)))
        self.assertTrue(np.all(opts.work == 960))
        self.assertEqual(len(menu([0, 1], [1., .5], [9, 0], cap=1).moves), 1)

    def test_invalid(self):
        for keys, scores, costs in [([1, 1], [1., 1.], [2, 2]), ([1], [0.], [1]),
                                    ([1], [np.nan], [2]), ([1], [1.], [-1])]:
            with self.assertRaises(ValueError):
                menu(keys, scores, costs)
        m = menu([0], [1.], [2])
        p = sparse.csr_matrix(np.ones((2, 3)))
        with self.assertRaisesRegex(ValueError, 'DF'):
            list(replay(m, {}, p, [0], [3]))
        with self.assertRaisesRegex(ValueError, 'Dictionary'):
            list(replay(m, {0: 1.}, p, [0], [3]))
        p = sparse.csr_matrix(np.ones((2, 2)))
        self.assertTrue(p.has_canonical_format)
        p.indices[1] = 0
        with self.assertRaisesRegex(ValueError, 'order'):
            list(replay(m, {}, p, [0], [3]))
