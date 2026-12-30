"""Generated cases only. Independent score orderings and direct enumeration."""

from itertools import permutations, product
from math import fsum
import unittest
from unittest.mock import patch

import numpy as np

import l3_ceilings as cap
from l3_graded import D, evaluate
from l3_train_readout import blocks, project, summarize
from test_l3_lex_score import fixture
from test_l3_stream import ORDER, stream


FIELDS = ('ndcg10', 'recall100')
NAMES = ('band', 'mass', 'scale', 'support')


def pair():
    eyes = np.eye(128)[:2]
    return (np.arange(2), np.ones(2), eyes, eyes)


def zero():
    return np.zeros((1, 128, 128))


def ambiguity(flat, *, coupled=False):
    """Same scores, different amplitude information on the two active atoms."""
    x = np.zeros((101, 3), dtype=np.float16)
    x[0, :2] = [.5, .5] if flat else [.875, .125]
    if coupled:
        x[1:] = x[0]
    else:
        x[1:, 2] = 1.
    index = stream(x)
    lex = fixture(['z'] + ['a'] * 100)
    alpha = (.125 if coupled else 1.125) / float(lex.score(['a'], 1.).scores[1])
    original, bounds = cap.observe(index, lex, ORDER, pair(), zero(), ['a'], alpha, [0], [3])
    w = np.zeros((1, 128, 128))
    w[0, 0, 0], w[0, 1, 1] = .25, -.25
    changed = project(*pair(), w)
    scores = index.hybrid(changed.keys, changed.weights[1], lex, ['a'], alpha,
                          lexical_order=ORDER).scores
    result = evaluate([(0, scores)], len(scores), [0], [3], sparse=True)
    return original, bounds, {k: result[k] for k in FIELDS}


def brute(grades, lo, hi, ext):
    # Optimize each binary layer independently over every endpoint and tie order.
    best = np.zeros(4)
    values = list(grades) + [0] * len(ext)
    for choice in product(*zip(lo, hi)):
        scores = choice + tuple(ext)
        for order in permutations([i for i, v in enumerate(scores) if v > 0.]):
            if any(scores[a] < scores[b] for a, b in zip(order, order[1:])):
                continue
            for h in (1, 2, 3):
                gain = fsum(d for i, d in zip(order, D) if values[i] >= h)
                best[h] = max(best[h], gain)
            best[0] = max(best[0], sum(values[i] >= 2 for i in order[:100]))
    ideal = fsum(d * g for d, g in zip(D, sorted(values, reverse=True)))
    return dict(ndcg10=fsum(best[1:]) / (ideal or 1.),
                recall100=best[0] / max(1, sum(g >= 2 for g in values)))


class Ceilings(unittest.TestCase):
    def test_same_rank_opposite_room(self):
        a, free, changed = ambiguity(False)
        b, blocked, same = ambiguity(True)
        self.assertEqual(a, b)
        self.assertEqual(changed, free['band'])
        self.assertEqual(same, blocked['mass'])
        for field in FIELDS:
            self.assertEqual(changed[field], 1.)
            self.assertEqual(same[field], 0.)
            self.assertEqual(blocked['scale'][field], 1.)

    def test_shared_scores_prevent_witness(self):
        # The target and 100 rivals have the SAME two-coordinate vector.
        # Their lexical ordering cannot change at any semantic scale.
        _, relax, actual = ambiguity(False, coupled=True)
        self.assertEqual(relax['band']['ndcg10'], 1.)
        self.assertEqual(actual['recall100'], 0.)

    def test_layers_by_independent_endpoint_permutations(self):
        rng = np.random.default_rng(31901)
        for _ in range(64):
            lo = rng.integers(0, 3, 4)
            hi = lo + rng.integers(0, 2, 4)
            ext, grades = rng.integers(0, 3, 1), rng.integers(0, 4, 4)
            ref = brute(grades, lo, hi, ext)
            result = cap.optimistic(grades, lo, hi, ext)
            for k in FIELDS:
                self.assertAlmostEqual(ref[k], result[k], places=14)

    def test_ties_saturation_no_double_count(self):
        for ahead in (0, 8, 9, 10, 98, 99, 100, 120):
            ext = np.r_[np.ones(150), np.full(ahead, 2.)]
            frontier = np.empty(0)
            for row in np.array_split(ext, 13):
                frontier = cap._largest(frontier, row, [])
            np.testing.assert_array_equal(np.sort(frontier), np.sort(ext)[-100:])
            # One grade-1 above both useful documents; no self competition.
            scores = np.array([1., 1., 3.])
            out = cap.optimistic(np.array([3, 2, 1]), scores, scores, frontier)
            self.assertEqual(out['recall100'], max(0, min(2, 99 - ahead)) / 2)
            weights = D + (0.,) * 120
            dcg = 1. + 3 * weights[ahead + 1] + 2 * weights[ahead + 2]
            self.assertAlmostEqual(out['ndcg10'], dcg / (3 + 2 * D[1] + D[2]))

    def test_missing_atom_and_zero_denominator(self):
        x = np.zeros((110, 3), dtype=np.float16)
        x[:, 2] = 1.
        for grade in (0, 3):
            lex = fixture(['a b'] + ['a a a'] * 109)
            for terms in ([], ['a']):
                rows, caps = cap.observe(stream(x), lex, ORDER, pair(), zero(),
                                         terms, 1., [0], [grade])
                self.assertEqual(rows[0]['ndcg10'], 0.)
                self.assertEqual(caps['scale'], dict(ndcg10=0., recall100=0.))
                self.assertEqual(caps['support']['recall100'], float(bool(terms and grade)))

    def test_three_key_vertices(self):
        rng = np.random.default_rng(31902)
        for _ in range(32):
            w = rng.integers(1, 10, size=3).astype(float)
            x = rng.uniform(size=(8, 3))
            all_w = [q for q in product(*(np.arange(i, 3 * i + 1) / 2 for i in w))
                     if sum(q) == sum(w)]
            np.testing.assert_allclose(cap.band_max(w, x), (x @ np.array(all_w).T).max(1),
                                       rtol=1.e-14)

    def test_grid_over_masses_and_scales(self):
        rng = np.random.default_rng(31903)
        for _ in range(24):
            x = rng.integers(0, 6, size=(173, 3)).astype(np.float16)
            x[:, 2] = 1.
            ids = rng.choice(len(x), 13, replace=False)
            g = rng.integers(0, 4, len(ids))
            texts = ['a ' * i + 'z' for i in rng.integers(0, 10, len(x))]
            idx, lex = stream(x), fixture(texts)
            terms = ['a', 'a']
            _, caps = cap.observe(idx, lex, ORDER, pair(), zero(), terms, .7, ids, g)
            for t, scale in product(range(17), (1., 3.)):
                w = scale * np.array([t, 16 - t]) / 8.
                name = 'scale' if scale != 1. else 'band' if 4 <= t <= 12 else 'mass'
                v = lex.score(terms, .7, initial=x[:, :2] @ w).scores
                actual = evaluate([(0, v)], len(v), ids, g, sparse=True)
                for k in FIELDS:
                    self.assertLessEqual(actual[k], caps[name][k] + 1.e-12)

    def test_extremes_and_zero_slot(self):
        f16 = np.finfo(np.float16)
        w = np.array([float(f16.smallest_subnormal), 0., float(f16.max)])
        eyes = np.eye(128)[:3]
        eyes[1] = 0.
        x = np.array([[w[0], 0, w[0]], [0, 0, w[-1]], [0, 2., 0]], dtype=np.float16)
        args = stream(x), fixture(['a', 'a', 'z']), ORDER
        rows, caps = cap.observe(*args, (np.arange(3), w, eyes, eyes), zero(), [], .1,
                                 [2, 1, 0], [2, 3, 0])
        self.assertEqual(rows[0]['recall100'], .5)
        self.assertEqual(caps['support']['recall100'], .5)

    def test_component_and_order_veto(self):
        idx = stream(np.array([[1, 0], [2, 1]], np.float16))
        lex = fixture(['a', 'a z'])
        args = (idx, lex, ORDER, pair(), zero(), ['a'], 1., [1], [2])
        with self.assertRaisesRegex(ValueError, 'Document order'):
            cap.observe(idx, lex, '2' * 64, *args[3:])
        query = project(*pair(), zero())
        for i, shift, error in ((0, .01, 'Frozen'), (1, .01, 'Judged'),
                                (1, 10., 'Out-of-band'), (-2, .01, 'Frozen')):
            data = list(blocks(idx, query.keys, query.weights, lex, ['a'], 1.,
                               lexical_order=ORDER))
            data[0][1][1, i] += shift
            with patch('l3_ceilings.blocks', return_value=iter(data)):
                with self.assertRaisesRegex(ValueError, error):
                    cap.observe(*args)
        with patch('l3_ceilings._impacts', return_value=np.ones((1, 2))):
            with self.assertRaisesRegex(ValueError, 'Semantic coordinates'):
                cap.observe(*args)

    def test_broken_inputs(self):
        for lower, upper in ((-1., 0.), (1., 0.), (0., np.nan)):
            with self.assertRaises(ValueError):
                cap.optimistic(np.array([2]), np.array([lower]), np.array([upper]),
                               np.empty(0))
        with self.assertRaisesRegex(ValueError, 'Query too long'):
            cap.observe(None, None, ORDER, pair(), zero(), ['a'] * 65537, 1., [0], [2])


def direct(index, lex, terms, query, alpha, ids, grades):
    """Slow check: count every strict rival in full vectors, no heap or tiles lookup."""
    w = query.weights[0]
    s = index.score(query.keys, w).scores
    b = alpha * lex.score(terms, 1.).scores
    x = np.empty((len(ids), len(w)))
    for j, key in enumerate(query.keys):
        x[:, j] = index.score([key], [1.]).scores[ids]
    np.testing.assert_array_equal(x @ w, s[ids])
    extra = []
    for row in x:
        left = .5 * w.sum()
        total = .5 * np.dot(w, row)
        for i in np.argsort(row)[::-1]:
            add = min(left, w[i])
            left -= add
            total += add * row[i]
        extra.append(total)
    ideal = fsum(d * int(g) for d, g in zip(D, sorted(grades, reverse=True)))
    caps = {}
    for name in NAMES:
        if name == 'band':
            floor = b + .5 * s
            upper = b[ids] + extra
        elif name == 'mass':
            floor = b.copy()
            upper = b[ids] + w.sum() * x.max(1)
        elif name == 'scale':
            floor = b.copy()
            upper = np.where(s[ids] > 0., np.inf, b[ids])
        else:
            floor = np.zeros_like(b)
            upper = np.where((b + s)[ids] > 0., np.inf, 0.)
        floor *= 1. - cap.GUARD
        gains = []
        for h in range(1, 4):
            scores = floor.copy()
            pos = grades >= h
            scores[ids[pos]] = upper[pos] * (1. + cap.GUARD)
            order = sorted(ids[pos], key=lambda i: -scores[i])
            hits, previous = 0, []
            for i in order:
                if scores[i] == 0.:
                    continue
                rank = np.count_nonzero(scores > scores[i]) + previous.count(scores[i])
                previous.append(scores[i])
                if rank < len(D):
                    gains.append(D[rank])
                hits += int(rank < 100)
            if h == 2:
                recall = hits / max(1, int(pos.sum()))
        caps[name] = dict(ndcg10=fsum(gains) / (ideal or 1.), recall100=recall)
    return caps


def rehearsal():
    from hashlib import sha256
    import json
    import resource
    import sys
    import time

    import l3_train_dry as dry
    from l3_stream import TILE
    from l3_supply import require

    def raw(rows):
        return json.dumps(rows, sort_keys=True, allow_nan=False,
                          default=lambda x: x.item()).encode()

    t0 = time.monotonic()
    rng = np.random.default_rng(dry.SEED)
    index = dry.semantic(rng)
    lex, terms = dry.lexical()
    eyes = np.eye(128)[:64]
    matrices = np.stack([np.diag(rng.uniform(-.25, .25, 128)) for _ in range(42)])
    inputs = np.arange(64), np.arange(1, 65) / 64., eyes, eyes
    q = project(*inputs, matrices)
    ids = np.array([dry.N - 1, 0, TILE * 4, 19, 37, 1, TILE + 27])
    grades = np.array([1, 3, 2, 1, 0, 2, 3])
    alpha = .005
    t1 = time.monotonic()
    source = blocks(index, q.keys, q.weights, lex, terms, alpha, lexical_order=index.order)
    original = summarize(source, index.n, ids, grades, trace=True)
    t2 = time.monotonic()
    rows, caps = cap.observe(index, lex, index.order, inputs, matrices, terms, alpha, ids, grades)
    t3 = time.monotonic()
    require(len(rows) == 45 and raw(original) == raw(rows), 'Changed output')
    require(direct(index, lex, terms, q, alpha, ids, grades) == caps, 'Full floor count')
    a, free, hit = ambiguity(False)
    b, blocked, miss = ambiguity(True)
    require(raw(a) == raw(b), 'Unequal counterexample')
    cases = dict(frozen=sha256(raw(a)).hexdigest(), free=free, blocked=blocked,
                 changed=hit, unchanged=miss)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rss = usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    elapsed = time.monotonic() - t0
    require(elapsed < 120 and rss < 3 * 2 ** 30, 'Synthetic budget')
    return dict(geometry=dict(positions=dry.N, seed=dry.SEED, arms=len(rows),
                              hash=sha256(raw(rows)).hexdigest(), caps=caps,
                              frozen={k: rows[0][k] for k in FIELDS},
                              visits=[rows[0][k] for k in ('semantic_visits', 'lexical_visits')]),
                counterexample=cases, synthetic=True, numpy=np.__version__,
                timings=dict(plain=t2 - t1, wrapped=t3 - t2, total=elapsed, peak=rss))


if __name__ == '__main__':
    import json

    print(json.dumps(rehearsal(), sort_keys=True, allow_nan=False))
