"""No real slates or checkpoints. Check exact contributions, ties and paired draws."""

from itertools import permutations, product
from math import log2
from unittest import TestCase

import numpy as np

from l3_dense_readout import Judgments, Signed, score
from l3_rank_trace import ABSENT, CENSORED, compare, fraction, summary, topics
from l3_train_heads import ledger, score_one, validate
from l3_train_pairs import Panel, report
from l3_train_readout import summarize
from test_l3_lex_score import fixture
from test_l3_signed_readout import batches, mapping, questions
from test_l3_stream import ORDER, stream
from test_l3_train_heads import source


def simple(scores, ids, grades, *, signed=False, trace=True):
    x = np.asarray(scores, dtype=float)
    n = len(x)
    cuts = range(0, n, 133)
    if signed:
        state = Signed(n, ids, grades, [], trace=trace)
        for i in cuts:
            state.consume(i, x[i:i + 133], None, 1.)
        return state.finish()['dense']
    blocks = ((i, np.tile(x[i:i + 133, None], (1, 3)), 0, 0) for i in cuts)
    return summarize(blocks, n, ids, grades, trace=trace)[0]


def raw_credit(a, b, ids, grades):
    """Independently mix judged and unjudged comparisons, then permute ties."""
    ideal = sum(g / log2(j + 2) for j, g in enumerate(sorted(grades, reverse=True)[:10]))
    count = sum(g >= 2 for g in grades)
    mass = np.zeros(2)
    for i, grade in zip(ids, grades, strict=True):
        edges = [np.sign(a[j] - a[i] if j in ids else b[j] - b[i])
                 for j in range(len(a))]
        ties = [j for j, side in enumerate(edges) if not side]
        start = sum(side > 0 for side in edges)
        ranks = [start + order.index(i) + 1 for order in permutations(ties)]
        mass[0] += grade * np.mean([1 / log2(r + 1) if r <= 10 else 0. for r in ranks]) / ideal
        mass[1] += (grade >= 2) * np.mean([r <= 100 for r in ranks]) / count
    return mass


def experiment():
    """Three root sizes; opposing effects on identical sparse supports."""
    meta, files = source()
    bank = validate(meta, files.__getitem__)
    slots = np.array([0, 1, 2, 2, 3], dtype='<i4')
    docs = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype='f4')
    vectors = np.vstack([docs, docs[:2]])
    queries = questions(vectors, [('z',)] * len(vectors))
    rows = [([1, 4, 0, 2], grades) for grades in (
        [3, 2, 0, 1], [2, 0, 3, 0], [0, 0, 0, 0],
        [3, 1, 2, 2], [1, 1, 1, 0], [3, 0, 3, 0])]
    lex = fixture(['z', 'z', 'a', 'z', 'a'])
    idx = stream(np.eye(5, dtype='f2'))
    eye = np.eye(128)[:2]
    inputs = ([0, 1], [1., 1.], eye, eye)

    def run(trace):
        truth = Judgments(ORDER, queries.topics, rows)
        dense = score(mapping(slots, docs), batches(docs), queries, truth, lex,
                      lexical_order=ORDER, beta=.25, trace=trace)
        sparse = [
            (i, score_one(bank, idx, lex, ORDER, inputs, ('z',), *row, trace=trace))
            for i, row in zip(queries.topics, rows, strict=True)
        ]
        return sparse, dense

    traced = run(True)
    original = run(False)
    ledgers = {}
    for new, old in zip(traced, original, strict=True):
        for (i, left), (j, right) in zip(new, old, strict=True):
            stripped = {k: {m: x for m, x in v.items() if m != 'trace'}
                        for k, v in left.items()}
            if i != j or stripped != right:
                raise AssertionError('Original metric drift')
        for name in old[0][1]:
            series = [(i, arm[name]) for i, arm in old]
            ledgers[name] = ledger(series, queries.topics, dense=old is original[1])
    roots = np.array([8, 8, 8, 9, 9, 10])
    return (*traced, Panel(queries.topics, roots, ledgers))


class TraceTests(TestCase):
    def test_permutation_reference(self):
        ids = [4, 1, 0, 6]
        grades = [2, 1, 0, 3]
        rng = np.random.default_rng(34051)
        for _ in range(20):
            a, b = rng.integers(-2, 5, (2, 13))
            rows = [simple(x, ids, grades, signed=True) for x in (a, b)]
            actual, enters, leaves = compare(*rows, fixed=False)
            self.assertEqual((enters, leaves), (0, 0))
            aa, ab, ba, bb = [raw_credit(x, y, ids, grades)
                              for x, y in product((a, b), repeat=2)]
            np.testing.assert_allclose(actual[1], .5 * (ba - aa + bb - ab), atol=1e-13)
            np.testing.assert_allclose(actual[2], .5 * (ab - aa + bb - ba), atol=1e-13)

    def test_recall_cancellation(self):
        old = simple([1, 2] + [2] * 99 + [0], [0, 1], [3, 0])
        new = simple([1, .5] + [2] * 100, [0, 1], [3, 0])
        self.assertEqual(new['trace'][0].counts[2:], CENSORED)
        delta, _, _ = compare(old, new, fixed=True)
        np.testing.assert_array_equal(delta[:, 1], [0., .5, -.5])
        self.assertEqual(old['recall100'], new['recall100'])

    def test_tie_at_recall_cut(self):
        row = simple([2] * 99 + [1] * 102, [200], [2])
        self.assertEqual(row['trace'][0].counts, (0, 0, 99, 101))
        self.assertEqual(row['recall100'], 1 / 102)

    def test_many_judgments_and_spilled_tie(self):
        ids = np.arange(1101)
        grades = np.zeros(len(ids), dtype=int)
        grades[-1] = 3
        x = np.r_[np.full(1100, 4), 1, np.ones(1901), np.full(99, 3)]
        for signed in (True, False):
            row = simple(x, ids, grades, signed=signed)
            old = simple(x, ids, grades, signed=signed, trace=False)
            trace = row.pop('trace')
            self.assertEqual(old, row)
            self.assertEqual(trace[-1].counts, (1100, 0, 99, 1901))
            self.assertEqual(fraction((0, 0), trace[-1].counts[2:])[1], 1 / 1902)

    def test_absent_is_not_negative(self):
        sparse = simple([0, 0], [0, 1], [1, 3])
        signed = simple([-1, 0], [0, 1], [1, 3], signed=True)
        self.assertEqual(sparse['trace'][0].counts, ABSENT)
        delta, enters, leaves = compare(sparse, signed, fixed=False)
        self.assertEqual((enters, leaves), (2, 0))
        np.testing.assert_allclose(delta[0], [1., 1.], atol=1e-15, rtol=0)
        np.testing.assert_array_equal(delta[1:], np.zeros((2, 2)))

    def test_equal_eligibility_count_not_identity(self):
        a = simple([1, 0], [0, 1], [0, 0])
        b = simple([0, 1], [0, 1], [0, 0])
        self.assertEqual(a['eligible'], b['eligible'])
        with self.assertRaises(ValueError):
            compare(a, b, fixed=True)
        self.assertEqual(compare(a, b, fixed=False)[1:], (1, 1))

    def test_order_and_score_rejected(self):
        row = simple([1, 2], [0, 1], [3, 0])
        for bad in (dict(row, trace=row['trace'][::-1]), dict(row, ndcg10=1.)):
            with self.assertRaises(ValueError):
                compare(row, bad, fixed=False)

    def test_unused_control_drift_is_not_invisible(self):
        sparse, dense, panel = experiment()
        row = sparse[0][1]['31011-0-noise']
        items = list(row['trace'])
        items[0] = items[0]._replace(counts=ABSENT)
        items[2] = items[2]._replace(counts=(0, 0, 0, 0))
        row['trace'] = tuple(items)
        with self.assertRaisesRegex(ValueError, 'Changed hybrid support'):
            topics(sparse, dense, panel)

    def test_all_systems_and_paired_masks(self):
        sparse, dense, panel = experiment()
        self.assertEqual(len(panel.ledgers), 47)
        values, changes = topics(sparse, dense, panel)
        # Positions 2 and 4 are outside both queried atoms and lexical term z.
        self.assertEqual(tuple(changes), (12, 0))
        self.assertTrue((values[:, :2, 0] == 0).all())
        for mask, seed in [(slice(None), 34023), (panel.roots != 8, 34027)]:
            primary = report(panel, mask, seed)
            audit = summary(values, panel.roots, mask, primary)
            self.assertEqual(audit['draws'], primary['draws'])
            with self.assertRaises(ValueError):
                summary(values, panel.roots, mask, dict(primary, draws='broken'))
        with self.assertRaises(ValueError):
            topics(sparse, dense[::-1], panel)
        with self.assertRaises(ValueError):
            topics(sparse[:-1], dense, panel)
