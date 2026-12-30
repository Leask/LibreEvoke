"""L3.4 signed controls, separate from the L3.5 document pilot suite."""

from hashlib import sha256
import math
from unittest import TestCase

import numpy as np

from l3_dense_readout import (
    BLOCK, SYSTEMS, TILE, Corpus, Judgments, Queries, calibration, dots,
    lexical_tile, recurring, score,
)
from l3_graded import evaluate
from l3_train_heads import ledger
from l3_train_readout import lexical_parts
from test_l3_lex_score import fixture


ORDER = '3' * 64


def sha(x):
    return sha256(x).hexdigest()


def batches(docs):
    return [(i, docs[i:i + BLOCK]) for i in range(0, len(docs), BLOCK)]


def mapping(slots, docs):
    first = np.unique(slots, return_index=True)[1].astype('<i4')
    return Corpus(ORDER, slots, first, dict(slot=sha(slots), first=sha(first)),
                  tuple(sha(x) for _, x in batches(docs)))


def questions(q, terms):
    return Queries(np.arange(len(q))[::-1], q, sha(q), tuple(terms))


def signed(q, docs):
    return np.array([math.fsum(float(a) * float(b) for a, b in zip(q, row, strict=True))
                     for row in docs])


def reference(values, ids, grades):
    expected = evaluate([(0, values)], len(values), ids, grades, sparse=False)
    ranked = np.sort(values)[::-1]
    ties = {}
    for k in (10, 50, 100, 1000):
        sizes = 0, 0
        if k <= len(ranked):
            at = ranked[k - 1]
            sizes = int((values == at).sum()), k - int((values > at).sum())
        ties[str(k)] = sizes
    return dict(**expected, ties=ties)


class Dense(TestCase):
    def check(self, slots, docs, queries, lex, rows, beta=.17, *, exact=True):
        corpus = mapping(slots, docs)
        truth = Judgments(ORDER, queries.topics, rows)
        result = score(corpus, batches(docs), queries, truth, lex, lexical_order=ORDER, beta=beta)
        dense = np.full((len(queries.topics), len(slots)), np.nan)
        for i, j, block in dots(corpus, batches(docs), queries):
            dense[j:j + len(block), i:i + block.shape[1]] = block
        for i, (ordinal, metrics) in enumerate(result):
            self.assertEqual(ordinal, queries.topics[i])
            d = signed(queries.vectors[i], docs)[slots]
            if exact:
                self.assertEqual(dense[i].tobytes(), d.tobytes())
            else:
                np.testing.assert_allclose(dense[i], d, rtol=0, atol=1e-12)
            raw = lex.score(queries.terms[i], 1.)
            parts = lexical_parts(lex, queries.terms[i], 1.)
            chunks = [lexical_tile(parts, lex.norm, a, min(149, len(d) - a))[0]
                      for a in range(0, len(d), 149)]
            self.assertEqual(np.concatenate(chunks).tobytes(), raw.scores.tobytes())
            for name, scores in zip(SYSTEMS, (d, d + beta * raw.scores), strict=True):
                expected = reference(scores, *rows[i])
                expected['lexical_visits'] = raw.full_visits if name == 'dense_bm25' else 0
                self.assertEqual(metrics[name], expected)
        for name in SYSTEMS:
            column = ledger([(i, x[name]) for i, x in result], queries.topics, dense=True)
            self.assertIsNone(column.visits)
            self.assertTrue((column.eligible == len(slots)).all())
        return result

    def test_alias_cutoffs_all_signed_and_late_ties(self):
        u = 2 * TILE + 11
        # An insertion before the next representative is still in the old tile.
        slots = np.insert(np.arange(u, dtype='<i4'), [2, TILE, TILE + 1, u],
                          [0, 3, 1, TILE])
        docs = np.zeros((u, 3), dtype='<f4')
        docs[:, 0] = -1
        docs[TILE:TILE + 1700, 0] = 1
        q = np.eye(3, dtype='<f4')
        queries = questions(q, [('x', 'x', 'y'), ('missing',), ('x',)])
        words = ['y'] * len(slots)
        words[2] = 'x x x'
        lex = fixture(words)
        rows = (([len(slots) - 1, 2, 0, TILE], [3, 2, 1, 0]),
                ([0, 3], [1, 0]), ([0, 2], [0, 3]))
        self.assertEqual(recurring(mapping(slots, docs)).tolist(), [1, TILE])
        out = self.check(slots, docs, queries, lex, rows)
        self.assertEqual(out[0][1]['dense']['ties']['10'], (1701, 10))
        self.assertEqual(out[1][1]['dense']['ties']['1000'], (len(slots), 1000))
        self.assertEqual(out[2][1]['dense_bm25']['ndcg10'], 1.)
        self.assertLess(out[2][1]['dense']['ndcg10'], .01)

    def test_negative_scores_eligible(self):
        slots = np.arange(13, dtype='<i4')
        q = questions(np.ones((1, 1), '<f4'), [()])
        docs = -np.ones((len(slots), 1), '<f4')
        result = self.check(slots, docs, q, fixture(['a'] * len(slots)), [([5], [3])])
        self.assertEqual(result[0][1]['dense']['ties']['10'], (13, 10))

    def test_random_partial_batches(self):
        rng = np.random.default_rng(34033)

        def vectors(n):
            x = rng.normal(size=(n, 17))
            return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype('<f4')

        n, m = 87, 131
        q = questions(vectors(m), [('a', 'c', 'b')] * m)
        lex = fixture(['a a' if i % 3 else 'c b' for i in range(n)])
        rows = [([3, 30, 2, 1], [0, 3, 2, 1])] * m
        self.check(np.arange(n, dtype='<i4'), vectors(n), q, lex, rows, exact=False)

    def test_vector_order_hash_and_eof(self):
        docs = np.ones((BLOCK + 1, 1), '<f4')
        corpus = mapping(np.arange(len(docs), dtype='<i4'), docs)
        q = questions(docs[:1], [()])
        pieces = batches(docs)
        for stream in ([], pieces[:1], pieces[::-1], pieces + [None],
                       [(0, -pieces[0][1]), pieces[1]]):
            with self.assertRaises(ValueError):
                list(dots(corpus, stream, q))
        for value in (np.nan, np.inf, .999):
            x = np.full((1, 1), value, '<f4')
            with self.assertRaises(ValueError):
                list(dots(corpus, pieces, questions(x, [()])))

    def test_mapping_and_ledger_orders(self):
        docs = np.ones((3, 1), '<f4')
        c = mapping(np.array([0, 1, 0, 2], dtype='<i4'), docs)
        q = questions(docs[:2], [(), ()])
        lex = fixture(['a'] * 4)
        truth = Judgments(ORDER, q.topics, [([2], [0])] * 2)
        bad = np.array([0, 1, 2, 2], dtype='<i4')
        for modified in (c._replace(slot=bad), c._replace(slot=bad, mapping=dict(
                c.mapping, slot=sha(bad)))):
            with self.assertRaises(ValueError):
                recurring(modified)
        for labels, order, beta in ((truth._replace(topics=q.topics[::-1]), ORDER, .2),
                                    (truth, '4' * 64, .2),
                                    (truth._replace(order='4' * 64), ORDER, .2),
                                    (truth, ORDER, 0.), (truth, ORDER, np.nan)):
            with self.assertRaises(ValueError):
                score(c, batches(docs), q, labels, lex, lexical_order=order, beta=beta)

    def test_fit_calibration(self):
        d = np.tile(np.arange(5.) / 4 - .5, (256, 1))
        b = d * 4 + np.arange(256.)[:, None] + 2
        self.assertEqual(calibration(d, b)['beta'], .25)
        # Repeated 0.11 can have a nonzero centered norm from rounding alone.
        with self.assertRaises(ValueError):
            calibration(d, np.full_like(b, .11))
        for x, y in ((d, -b), (d, b[:255]), (d, np.zeros_like(b)), (d * 3, b),
                     (d, np.column_stack([b, b[:, 0]])), (np.full_like(d, np.nan), b)):
            with self.assertRaises(ValueError):
                calibration(x, y)
