"""Grouped multi-positive training on human order only."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l2_metrics import delta

ARMS = ('Group', 'Single', 'Edge', 'Sham')


def events(y):
    if y.ndim != 1 or not len(y) or not np.isin(y, np.arange(4)).all():
        raise ValueError('Required: a graded list')
    return [(np.flatnonzero(y == g), np.flatnonzero(y < g)) for g in np.unique(y)[1:]]


def coverage(scores, y, sizes):
    if scores.shape != y.shape or not np.isfinite(scores).all() or sizes.sum() != len(y):
        raise ValueError('Incomplete lists')
    result = np.full(len(sizes), np.nan)
    for i, (b, n) in enumerate(zip(sizes.cumsum(), sizes, strict=True)):
        edges = events(y[b - n:b])
        if edges:
            z = scores[b - n:b]
            gaps = np.array([z[p].min() - z[m].max() for p, m in edges])
            result[i] = np.mean(.5 + .5 * np.sign(gaps))
    return result


def build(grade, rows, seed=22101):
    rng = np.random.default_rng(seed)
    actual, sham, counts = {}, {}, np.zeros(4, dtype=np.int64)
    for i, a, b in rows:
        if i in actual or a < 0 or b <= a or b > len(grade):
            raise ValueError('Invalid training order')
        labels = grade[a:b]
        actual[i], sham[i] = events(labels), events(rng.permutation(labels))
        if not actual[i]:
            raise ValueError('No strict comparisons')
        for p, n in actual[i]:
            k = len(p) * len(n)
            counts += [1, int(len(p) > 1), k, k if len(p) > 1 else 0]
    return actual, sham, counts.tolist()


def objective(z, groups, arm):
    if not groups or z.ndim != 1 or arm not in ARMS:
        raise ValueError('No graded groups or invalid arm')
    z = z.double()
    terms = []
    for p, n in groups:
        good, bad = z[p], z[n]
        if arm == 'Edge':
            term = softplus(bad[:, None] - good).mean()
        else:
            t = torch.logsumexp(bad, 0) - good
            term = softplus(t).mean() if arm == 'Single' else softplus(torch.logsumexp(t, 0))
        terms.append(term)
    return torch.stack(terms).mean()


def compare(rows, work):
    names = {'zero', *ARMS}
    if set(rows) != names or set(work) != names:
        raise ValueError('Incomplete arms')
    results = {}
    for i, name in enumerate(('known_e_100', 'ndcg', 'strict', 'events')):
        valid = np.isfinite(rows['zero'][i])
        if not valid.any() or any(not np.array_equal(valid, np.isfinite(x[i])) for x in rows.values()):
            raise ValueError('Coverage changed')
        z = rows['Group'][i][valid]
        results[name] = {k: delta(z, rows[k][i][valid]) for k in sorted(names - {'Group'})}
    checks = dict(gain=min(v['mean'] for v in results['ndcg'].values()) >= .001,
                  lower=results['ndcg']['zero']['ci'][0] > 0.,
                  separation=min(results['events'][k]['mean'] for k in ('Edge', 'zero')) > 0.,
                  retention=min(results[k]['zero']['mean'] for k in ('strict', 'known_e_100')) >= -.002,
                  cost=max(work['Group'][k] / work['zero'][k] for k in ('mean', 'p95', 'count')) <= 1.02)
    return dict(checks=checks, advance=all(checks.values()), effects=results)
