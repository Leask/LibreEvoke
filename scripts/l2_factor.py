"""Paired supervision and measurement for L2.2c, on exposed development lists."""

import numpy as np

from l2_metrics import delta, evaluate

ARMS = {'A': ('fixed', 'human'), 'C': ('dynamic', 'human'),
        'B': ('fixed', 'teacher'), 'D': ('dynamic', 'teacher'),
        'S': ('fixed', 'shuffle'), 'T': ('dynamic', 'shuffle')}


def plan(y, t, sizes, seed):
    if y.shape != t.shape or len(y) != sum(sizes) or not np.isfinite(t).all():
        raise ValueError('Invalid training data')
    rng = np.random.default_rng(seed)
    result = t.copy()
    rows = []
    a = 0
    for i, n in enumerate(sizes):
        b = a + int(n)
        grades = np.unique(y[a:b])
        if len(grades) > 1:
            rows.append((i, a, b))
            for g in grades:
                ix = a + np.flatnonzero(y[a:b] == g)
                result[ix] = rng.permutation(t[ix])
        a = b
    if not rows:
        raise ValueError('No human preference')
    return rows, result


def turnover(before, after, fixed):
    if before.shape != after.shape or (after.getnnz(axis=1) == 0).any():
        raise ValueError('Bad representation')
    shared = before.sign().multiply(after.sign()).nnz
    added = after.nnz - shared
    lost = before.nnz - shared
    if fixed and (added or lost):
        raise ValueError('Fixed arm changed posting identities')
    diff = after - before
    return dict(added=int(added), lost=int(lost), changed=int(diff.nnz),
                relative_norm=float(np.linalg.norm(diff.data) / np.linalg.norm(before.data)))


def summarize(arrays, grades, sizes, stats):
    if set(arrays) != set(ARMS) | {'zero'}:
        raise ValueError('Incomplete factorial')
    metrics, contrasts = {}, {}
    for channel in ('mixed', 'semantic'):
        values = {}
        for arm, data in arrays.items():
            ranks, pairs = evaluate(data[channel], grades, sizes).T
            metrics.setdefault(arm, {})[channel] = [float(ranks.mean()), float(np.nanmean(pairs))]
            values[arm] = ranks
        comparisons = [(k, 'zero') for k in ARMS]
        comparisons += [('D', 'C'), ('D', 'T'), ('B', 'A'), ('B', 'S'), ('C', 'A')]
        table = {a + '-' + b: delta(values[a], values[b]) for a, b in comparisons}
        table['interaction'] = delta(values['D'] - values['C'], values['B'] - values['A'])
        contrasts[channel] = table
    gaps = contrasts['mixed']
    gates = dict(
        effect=min(gaps[k]['mean'] for k in ('D-zero', 'D-C', 'D-T')) >= .001,
        interaction=gaps['interaction']['mean'] > 0.,
        lower=gaps['D-zero']['ci'][0] >= -.002,
        accuracy=metrics['D']['mixed'][1] - metrics['zero']['mixed'][1] >= -.002,
        work=max(stats['D']['ratios']) <= 1.02,
        censor=max(stats[k]['censored'] for k in ('A', 'B', 'S')) < .001)
    return dict(metrics=metrics, contrasts=contrasts, gates=gates,
                seed_replication=all(gates.values()))
