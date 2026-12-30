"""Attribute positive rank displacement and bound a change of verdict."""

import json
from pathlib import Path
import sys

import numpy as np

from l4_disagreement import BANK, QUERIES, REFERENCE, judgments
from l4_kp_encode import parent
from l4_kp_eval import collection, frozen, measure
from l4_run import ROOT, check, save, sha, verify
from l4_score import encoded


def burden(rank, pos, low):
    hits = np.sort(rank[pos])
    judged = np.searchsorted(np.sort(rank[low]), hits)
    other = hits - np.arange(len(hits)) - judged
    check((other >= 0).all(), 'Positions')
    return judged, other


def gain(low, other):
    ranks = np.arange(1, len(low) + 1) + low + other
    score = (1 / np.log2(1 + ranks[ranks <= 10])).sum()
    best = (1 / np.log2(2 + np.arange(min(10, len(low))))).sum()
    return np.array([score / best, (ranks <= 100).mean()])


def decompose(a, b, row):
    pos, low = row['positive'], row['negative']
    check(pos and low, 'Need both grades')
    la, ua = burden(a, pos, low)
    lb, ub = burden(b, pos, low)
    aa, bb = gain(la, ua), gain(lb, ub)
    ab, ba = gain(la, ub), gain(lb, ua)
    judged = ((aa - ba) + (ab - bb)) / 2
    other = ((aa - ab) + (ba - bb)) / 2
    check(np.allclose(judged + other, aa - bb, atol=1e-12, rtol=0), 'Attribution')
    return np.r_[aa - bb, judged, other, (lb - la).mean() / len(low)]


def bootstrap(rows, effects):
    groups = sorted({r['group'] for r in rows})
    idx = [groups.index(r['group']) for r in rows]
    agg = np.zeros((len(groups), effects.shape[1]))
    np.add.at(agg, idx, effects)
    draws = np.random.default_rng(46001).integers(len(groups), size=(10000, len(groups)))
    sims = agg[draws].sum(1) / np.bincount(idx)[draws].sum(1)[:, None]
    stats = np.stack([effects.mean(0), *np.quantile(sims, [.025, .975], axis=0)], axis=1)
    names = ['n10', 'r100', 'low_n10', 'low_r100', 'unknown_n10', 'unknown_r100', 'pair']
    return dict(zip(names, stats.tolist(), strict=True))


def best_curve(a, b, pos, unknown, k, discounted, limit):
    w = np.zeros(len(a))
    w[:k] = 1 / np.log2(np.arange(k) + 2) if discounted else 1.
    diff = w[a] - w[b]
    top = np.sort(diff[unknown])[::-1][:limit]
    gains = diff[pos].sum() + np.r_[0., np.cumsum(top)]
    totals = len(pos) + np.arange(len(gains))
    return gains / (np.cumsum(w)[totals - 1] if discounted else totals)


def frontier(curves, limit):
    """Max-plus convolution: best total at each exact extra-positive count."""
    best = np.full(limit + 1, -np.inf)
    best[0] = 0
    for curve in curves:
        updated = np.full_like(best, -np.inf)
        for cost, value in enumerate(curve[:limit + 1]):
            np.maximum(updated[cost:], best[:limit + 1 - cost] + value, out=updated[cost:])
        best = updated
    return best / len(curves)


def sensitivity(a, b, rows, docs, intervals):
    limit = 512
    curves = {k: [] for k in intervals}
    for ra, rb, row in zip(a, b, rows, strict=True):
        for scope, ids in zip(('all', 'same'), judgments(row, docs), strict=True):
            for name, k, dcg in [('n10', 10, True), ('r100', 100, False)]:
                key = name + '_' + scope
                curves[key].append(best_curve(ra, rb, row['positive'], ids, k, dcg, limit))
    result = {}
    for name, parts in curves.items():
        scores = frontier(parts, limit)
        _, base, cap = intervals[name]['interval']
        check(abs(scores[0] - base) < 1e-12 and scores.max() <= cap + 1e-12, 'Bounds')
        affordable = np.flatnonzero(scores >= -1e-12)
        first = int(affordable[0]) if affordable.size else None
        result[name] = dict(required=first, impossible=cap < -1e-12, best=scores.max(),
                            threshold=scores[first - 1:first + 1].tolist() if first else [])
    return result


def main(out, dense_pin, sample_pin):
    dense = verify(ROOT / 'runs/j01', dense_pin)
    audit = verify(ROOT / 'runs/j02', sample_pin)
    prior = json.loads((audit.parent / 'exit.json').read_text())
    check(prior['args'] == ['j01', dense_pin], 'Audit lineage')
    for path in (audit.parent / 'src').glob('*.py'):
        check(sha(path) == sha(Path(__file__).with_name(path.name)), 'Audit sources')
    docs, panel, *_ = collection(True)
    idx = [i for i, r in enumerate(panel) if not r['dev']]
    rows = [panel[i] for i in idx]
    check(len(rows) == 137 and len(docs) == 5583 and len({r['group'] for r in rows}) == 16,
          'Cohort')
    queries, *_ = parent('g05', QUERIES, 'allq')
    bank, *_ = parent('g04', BANK, 'bank')
    q = encoded(queries, 'query', [r['query'] for r in panel])
    d = encoded(bank, 'document', [r['text'] for r in docs])
    scores, *_ = frozen(docs, rows, {k: v[idx] for k, v in q.items()}, d)
    a = np.argsort(-scores['F'], axis=1, kind='stable').argsort(axis=1)
    b = np.load(dense / 'order.npy', allow_pickle=False).argsort(axis=1)
    effects = np.array([decompose(x, y, r) for x, y, r in zip(a, b, rows, strict=True)])
    old = verify(ROOT / 'runs/i05', REFERENCE)
    with np.load(old / 'metrics.npz', allow_pickle=False) as ref:
        for k, order in [('F', a), ('dense', b)]:
            check(np.array_equal(measure(-order, rows), ref[k]), 'Rank drift')
        check(np.allclose(effects[:, :2], (ref['F'] - ref['dense'])[:, :2],
                          atol=1e-12, rtol=0), 'Metric drift')
    intervals = json.loads((audit / 'summary.json').read_text())['bounds']
    save(out / 'summary.json', dict(attribution=bootstrap(rows, effects),
                                    budget=sensitivity(a, b, rows, docs, intervals)))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
