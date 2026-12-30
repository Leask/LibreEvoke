"""Optimistic score-gap bounds with a fixed lexical channel."""

import numpy as np

from l1_encode import check

TOL = 1.e-10
NAMES = ('Spectral', 'Box', 'Simplex')


def margins(w, e, h, old, d, actual, verify=False):
    """One optimizer per pair, not a shared ranker. All inputs FP64."""
    check((w > 0.).all() and np.all(np.isfinite(d)), 'Input')
    for x in (e, h):
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., atol=1.e-10, rtol=0.)
    sem = d @ w
    c = w * (d - (sem / w.sum())[:, None])
    left = np.linalg.qr(e.T, mode='r')
    # Repeated winning tokens have identical state vectors.
    unique, inverse = np.unique(h, axis=0, return_inverse=True)
    right = np.linalg.qr(unique.T, mode='r')[:, inverse.ravel()]
    reduced = (left * c[:, None, :]) @ right.T
    nuclear = np.linalg.svd(reduced, compute_uv=False).sum(axis=1)
    spec = old + .25 * nuclear
    box = old + .25 * np.abs(c).sum(axis=1)
    simple = old - sem + w.sum() * d.max(axis=1)
    result = np.column_stack((spec, box, simple))
    check(np.all(np.diff(result, axis=1) >= -TOL) and np.all(old <= spec + TOL)
          and np.all(actual <= spec + TOL), 'Nested sets')
    if verify:
        u, _, vt = np.linalg.svd((e.T * c[0]) @ h, full_matrices=False)
        a = (e @ (.25 * (u @ vt)) * h).sum(1)
        new = w * (1. + a - np.average(a, weights=w))
        check(new.min() > 0. and np.abs(a).max() <= .25 + TOL, 'Witness')
        np.testing.assert_allclose(new.sum(), w.sum(), atol=TOL, rtol=0.)
        np.testing.assert_allclose(old[0] + d[0] @ (new - w), spec[0], atol=TOL, rtol=0.)
    return result


def ceiling(counts):
    """Optimistically assign all positive positions subject to strict blockers."""
    check(counts.ndim == 2 and len(counts) and np.all(counts >= 0), 'Counts')
    ranks = np.sort(counts, axis=0) + 1
    for i in range(1, len(ranks)):
        ranks[i] = np.maximum(ranks[i], ranks[i - 1] + 1)
    ideal = np.sum(1. / np.log2(np.arange(min(10, len(counts))) + 2.))
    ndcg = ((ranks <= 10) / np.log2(ranks + 1.)).sum(axis=0) / ideal
    return np.column_stack((ndcg, (ranks <= 100).mean(axis=0)))


def summarize(rows):
    total = rows.sum(axis=0)
    check(total[0] > 0, 'Empty subset')
    eligible = rows[:, 0] > 0
    rates = rows[eligible] / rows[eligible, :1]
    return dict(topics=int(eligible.sum()), pairs=total.tolist(),
                fraction=(total / total[0]).tolist(), macro=rates.mean(axis=0).tolist())


def opportunity(old, now, teacher, best):
    bad = (old < -TOL) & (teacher > TOL)
    columns = (bad, bad & (now > TOL))
    possible = (best > TOL) & bad[:, None]
    blocked = (best < -TOL) & bad[:, None]
    return np.column_stack((*columns, possible, blocked)).sum(axis=0)


def decide(report):
    return {k: {name: bool(report[k][j + 5] >= .5) for j, name in enumerate(NAMES)}
            for k in ('fraction', 'macro')}
