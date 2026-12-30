"""Convex score chord diagnostics, including tied active margins."""

import numpy as np
from scipy.special import expit

from l1_encode import check


def parts(z, end):
    """Return right derivative, curvature, switch cost and total change."""
    check(z.shape == end.shape and z.ndim == 2 and len(z) > 0, 'Margins')
    check(np.isfinite(z).all() and np.isfinite(end).all(), 'Nonfinite')
    start = z.min(1)
    along = np.where(z == start[:, None], end, np.inf).min(1)
    finish = end.min(1)
    linear = -expit(-start) * (along - start)
    delta = np.logaddexp(0., -finish) - np.logaddexp(0., -start)
    switch = np.logaddexp(0., -finish) - np.logaddexp(0., -along)
    curve = delta - linear - switch
    check(curve.min() >= -1.e-12 and switch.min() >= -1.e-12, 'Convexity')
    return np.column_stack([linear, curve, switch, delta])


def spread(g, values):
    """Link effects are unscaled within-link means, not contributions."""
    n = len(g)
    check(n >= 2 and len(np.unique(g)) == n, 'Links')
    result = {}
    for name, x in values.items():
        check(x.shape == (n,) and np.isfinite(x).all(), 'Spread')
        leave = (x.sum() - x) / (n - 1)
        result[name] = dict(positive=int((x > 1.e-10).sum()),
                            negative=int((x < -1.e-10).sum()),
                            mean=float(x.mean()), largest=float(np.max(abs(x)) / n),
                            leave=[float(leave.min()), float(leave.max())])
    return result


def diagnose(z, end, sym, weights, link):
    """Summary for one task; weights are comparison and link averages."""
    g, ix = np.unique(link, return_inverse=True)
    check(weights.shape == (len(z), 2) and np.all(weights > 0.), 'Weights')
    check(np.allclose(weights.sum(0), 1.) and
          np.allclose(np.bincount(ix, weights[:, 1]), 1. / len(g)), 'Mass')
    loss = parts(z, end)
    centered = loss[:, 0] if sym is None else parts(z, sym)[:, 0]
    before = (z > 0.).all(1)
    after = (end > 0.).all(1)
    gain, drop = after & ~before, before & ~after
    win = after.astype(float) - before
    values = np.column_stack([loss, centered, win])
    average = weights.T @ values
    selected = {'direction': 0, 'total': 3, 'symmetric': 4, 'wins': 5}
    effects = {k: len(g) * np.bincount(ix, weights[:, 1] * values[:, i])
               for k, i in selected.items()}
    report = spread(g, effects)
    for k, j in selected.items():
        check(abs(report[k]['mean'] - average[1, j]) < 1.e-10, 'Mean')
    return dict(n=len(z), links=len(g), mean=average.tolist(), spread=report,
                gain=int(gain.sum()), drop=int(drop.sum()),
                changed_links=int(len(np.unique(ix[win != 0.]))))


def summary(row):
    """Disjoint fold summaries, weighted by task rows and by link counts."""
    sizes = np.array([[r['n'], r['links']] for r in row])
    w = sizes / sizes.sum(0)
    weighted = np.array([r['mean'] for r in row]) * w[:, :, None]
    val = weighted.sum(0)
    return dict(mean=val.tolist(), n=int(sizes[:, 0].sum()), links=int(sizes[:, 1].sum()),
                gain=sum(x['gain'] for x in row), drop=sum(x['drop'] for x in row),
                changed_links=sum(x['changed_links'] for x in row),
                spread=merge_spread(row, val[1]))


def merge_spread(row, average):
    """Recover extrema for removing a link across all disjoint folds."""
    total = sum(r['links'] for r in row)
    result = {}
    for name, j in [('direction', 0), ('total', 3), ('symmetric', 4), ('wins', 5)]:
        items = [v['spread'][name] for v in row]
        leave = []
        largest = 0.
        for r, info in zip(row, items):
            n = r['links']
            rest = average[j] * total - info['mean'] * n
            leave.extend((rest + (n - 1) * q) / (total - 1) for q in info['leave'])
            largest = max(largest, info['largest'] * n / total)
        result[name] = dict(mean=float(average[j]), largest=largest,
                            positive=sum(x['positive'] for x in items),
                            negative=sum(x['negative'] for x in items),
                            leave=[float(min(leave)), float(max(leave))])
    return result
