"""Independent checks for l3_query_leverage, plus a synthetic scale probe."""

import json
import math
import resource
import sys
import time
import unittest

import numpy as np

from l3_graded import evaluate
from l3_query_leverage import measure


def col(docs, values):
    return np.array(docs, dtype=np.int32), np.array(values, dtype=np.float64)


def full(n, columns, skip=None):
    score = np.zeros(n)
    for i, (docs, values) in enumerate(columns):
        if i != skip:
            np.add.at(score, docs, values)
    return score


def grade(score, ids, grades):
    r = evaluate([(0, score)], len(score), ids, grades, sparse=True)
    return np.array([r['ndcg10'], r['recall100']])


def credit(field, own, ids, grades):
    """Insert each target literally; enumerate positions within its tie."""
    ideal = sum(g / math.log2(i + 2)
                for i, g in enumerate(sorted(grades, reverse=True)[:10]))
    useful = sum(g >= 2 for g in grades)
    result = np.zeros(2)
    for doc, g in zip(ids, grades):
        x = own[doc]
        if x <= 0:
            continue
        rows = field.copy()
        rows[doc] = x
        a = int((rows > x).sum())
        b = int((rows >= x).sum())
        for rank in range(a, b):
            if rank < 10 and ideal:
                result[0] += g / ideal / math.log2(rank + 2) / (b - a)
            if rank < 100 and g >= 2:
                result[1] += 1 / useful / (b - a)
    return result


def check(n, columns, ids, grades, *, mixed=True):
    start = time.perf_counter()
    out = measure(n, columns, ids, grades)
    split = time.perf_counter()
    base = full(n, columns)
    m0 = grade(base, ids, grades)
    errors = [float(abs(m0 - out['metrics']).max())]
    visits = sum(len(d) for d, _ in columns)
    if (out['eligible'] != np.count_nonzero(base) or out['visits'] != visits
            or len(out['omissions']) != len(columns)):
        raise AssertionError('Base counts')
    for j, row in enumerate(out['omissions']):
        trial = full(n, columns, j)
        m1 = grade(trial, ids, grades)
        errors.append(float(abs(m1 - row['metrics']).max()))
        errors.append(float(abs(m1 - m0 - row['rival_relief'] + row['self_loss']).max()))
        lost = (base > 0) & (trial == 0)
        if (row['visits_saved'] != len(columns[j][0])
                or row['eligible_lost'] != lost.sum()
                or row['useful_lost'] != (lost[ids] & (np.asarray(grades) >= 2)).sum()):
            raise AssertionError('Omission counts')
        if mixed:
            m10 = credit(base, trial, ids, grades)
            m01 = credit(trial, base, ids, grades)
            errors.append(float(abs((m0 - m10 + m01 - m1) / 2 - row['self_loss']).max()))
            errors.append(float(abs((m01 - m0 + m1 - m10) / 2 - row['rival_relief']).max()))
    if not max(errors) <= 1.e-12:
        raise AssertionError(max(errors))
    return out, dict(max_error=max(errors), diagnostic_s=split - start,
                     reference_s=time.perf_counter() - split)


class LeverageTest(unittest.TestCase):
    def test_ties_and_abstentions(self):
        for n in (9, 10, 11, 99, 100, 101, 200, 221, 16651):
            out, _ = check(n, [col(range(n), np.ones(n)), col([], [])],
                           [n - 1, 0, 1], [3, 1, 2])
            self.assertEqual(out['omissions'][1]['prefix'], n)
            self.assertEqual(out['omissions'][0]['useful_lost'], 2)
        check(17, [], [4], [2])
        check(17, [col([], [])], [4], [0])
        check(17, [col([0], [1])], [4], [1])

    def test_newcomer(self):
        columns = [col(range(200), np.full(200, 2.)),
                   col(range(201), [1.] * 200 + [2.])]
        out, _ = check(300, columns, [200], [3])
        self.assertEqual(out['metrics'].tolist(), [0., 0.])
        drop = out['omissions'][0]
        self.assertEqual(drop['prefix'], 201)
        self.assertEqual(drop['metrics'].tolist(), [1., 1.])
        self.assertEqual(drop['eligible_lost'], 0)

    def test_subtraction_changes_a_tie(self):
        columns = [col([0], [.1]), col([0, 1], [.2, .2])]
        out, _ = check(2, columns, [0], [3])
        wrong = full(2, columns)
        wrong[0] -= .1
        self.assertEqual(grade(wrong, [0], [3])[0], 1.)
        self.assertAlmostEqual(out['omissions'][0]['metrics'][0], .8154648767857288)

    def test_same_cost_opposite_effect(self):
        columns = [col([0], [2]), col([1], [2]), col([0, 1], [1, 1])]
        out, _ = check(2, columns, [0], [3])
        a, b, _ = out['omissions']
        self.assertEqual(a['visits_saved'], b['visits_saved'])
        self.assertLess(a['metrics'][0], out['metrics'][0])
        self.assertGreater(b['metrics'][0], out['metrics'][0])

    def test_net_zero_hides_cancellation(self):
        out, _ = check(2, [col([0, 1], [2, 1]), col([0, 1], [1, .5])], [0], [3])
        drop = out['omissions'][0]
        self.assertTrue(np.array_equal(drop['metrics'], out['metrics']))
        self.assertAlmostEqual(drop['self_loss'][0], .1845351232142712)
        self.assertAlmostEqual(drop['rival_relief'][0], drop['self_loss'][0])

    def test_individually_free_jointly_costly(self):
        cols = [col([0], [1]), col([0], [1]), col([0, 1], [1, 1.5])]
        out, _ = check(2, cols, [0], [2])
        for drop in out['omissions'][:2]:
            self.assertEqual(drop['metrics'][0], 1.)
        self.assertLess(grade(full(2, cols[2:]), [0], [2])[0], 1.)

    def test_random_and_permuted_labels(self):
        rng = np.random.default_rng(3801)
        for _ in range(80):
            n = int(rng.integers(2, 740))
            cols = []
            for _ in range(int(rng.integers(1, 12))):
                docs = np.flatnonzero(rng.random(n) < rng.random())
                data = rng.choice([.1, .2, .3, .5, 1., 2., 2. ** -55], len(docs))
                cols.append(col(docs, data))
            ids = rng.choice(n, min(20, n), replace=False)
            grades = rng.integers(0, 4, len(ids))
            out, _ = check(n, cols, ids, grades)
            other = measure(n, cols, ids[::-1], grades[::-1])
            for a, b in zip(out['omissions'], other['omissions']):
                for key in ('metrics', 'self_loss', 'rival_relief'):
                    np.testing.assert_allclose(a[key], b[key], atol=1.e-12, rtol=0.)

    def test_hybrid_scorer(self):
        from test_l3_lex_score import fixture
        from test_l3_stream import ORDER, stream

        n = 407
        rng = np.random.default_rng(3811)
        x = rng.random((n, 5)).astype('f2')
        x[x < .55] = 0
        x[:, 0] = 1.
        x[:, 3] = 0.
        idx = stream(x, ())
        lex = fixture(['a b b' if i % 2 else 'c z' for i in range(n)])
        ids = [20, 1, 100, 303, 12]
        grades = [3, 1, 0, 2, 3]
        keys = np.arange(5)
        q = np.array([.5, .2, .14, .125, 1.1])
        scale = .15
        names = ['a', 'b', 'c']
        parts = list(x.astype('f8').T * q[:, None])
        parts += [lex.score([t], scale).scores for t in names]
        cols = [col(np.flatnonzero(p), p[p > 0]) for p in parts]
        out, _ = check(n, cols, ids, grades)
        for j in range(-1, len(cols)):
            keep = keys != j
            terms = [t for i, t in enumerate(names, len(keys)) if j != i]
            terms = terms[::-1] + ['unknown'] + terms
            score = idx.hybrid(keys[keep], q[keep], lex, terms, scale, lexical_order=ORDER)
            self.assertEqual(full(n, cols, j).tobytes(), score.scores.tobytes())
            saved = 0 if j < 0 else out['omissions'][j]['visits_saved']
            self.assertEqual(out['visits'] - saved,
                             score.lexical_visits + score.semantic_visits)

    def test_invalid(self):
        for docs, values in (([0, 0], [2, 3]), ([1, 0], [1, 1]), ([-1], [1]),
                             ([2], [1]), ([0], [np.inf]), ([1], [0]),
                             ([1], [-1]), ([0], [np.nan]), ([0], [])):
            with self.assertRaises(ValueError):
                measure(2, [col(docs, values)], [1], [3])
        with self.assertRaises(ValueError):
            measure(2, [col([1], [1.e308])] * 2, [1], [2])
        with self.assertRaises(ValueError):
            measure(2, [], [1, 1], [0, 3])
        with self.assertRaises(ValueError):
            measure(2, [], [1], [4])


def scale():
    """Generated stress case, not a model query or a speed benchmark."""
    n = 2303643
    t0 = time.perf_counter()
    rng = np.random.default_rng(3801)
    cols = []
    rates = [0.60, 0.42, 0.25, 0.13] + list(np.geomspace(.08, .0001, 60))
    for rate in rates + [.82, .53, .20, .05, .01, .001]:
        docs = np.flatnonzero(rng.random(n) < rate)
        impact = rng.integers(1, 80, len(docs)) / 16.
        cols.append(col(docs, impact * rng.uniform(.2, 2.)))
    original = full(n, cols)
    ranks = [0, 1, 5, 9, 10, 11, 20, 75, 99, 100, 102, 130, 220, 310, 1201]
    ids = (-original).argsort()[ranks]
    grades = np.array([3, 0, 1, 3, 2, 3, 0, 3, 2, 3, 2, 3, 2, 1, 2])
    del original
    out, stats = check(n, cols, ids, grades, mixed=False)
    rows = out['omissions']
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats.update(wall_s=time.perf_counter() - t0,
                 peak_bytes=peak if sys.platform == 'darwin' else peak * 1024,
                 seed=3801, corpus=n, columns=len(cols), labels=len(ids),
                 eligible=out['eligible'], visits=out['visits'],
                 prefix_rows=[r['prefix'] for r in rows],
                 visits_saved=[r['visits_saved'] for r in rows],
                 eligible_lost=[r['eligible_lost'] for r in rows],
                 python=sys.version.split()[0], numpy=np.__version__, platform=sys.platform)
    print(json.dumps(stats, allow_nan=False))


if __name__ == '__main__':
    if sys.argv[1:] == ['--scale']:
        scale()
    else:
        unittest.main()
