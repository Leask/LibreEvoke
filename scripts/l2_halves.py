"""One query per held half; two held halves per bootstrap unit."""

import numpy as np

from l2_metrics import delta, evaluate
from l2_project import project, target


def split(n, side):
    if n < 8 or side not in (0, 1):
        raise ValueError('Invalid half panel')
    return np.arange(1 - side, n, 2), np.arange(side, n, 2)


def fit(x, q, z, t, side, rng):
    train, test = split(len(z), side)
    r = target(z[train], t[train])
    return test, project(x[train], r, q), project(x[train], rng.permutation(r), q)


def paired(values):
    if len(values) % 2:
        raise ValueError('Missing half')
    v = values.reshape(-1, 2)
    n = np.isfinite(v).sum(1)
    return np.nansum(v, axis=1)[n > 0] / n[n > 0]


def report(scores, y, sizes):
    stats, rows = {}, {}
    for name, x in scores.items():
        ndcg, strict = evaluate(x, y, sizes).T
        rows[name] = paired(ndcg), paired(strict)
        if not len(rows[name][1]):
            raise ValueError('No strict pairs')
        stats[name] = dict(ndcg=float(rows[name][0].mean()), strict=float(rows[name][1].mean()))
    gaps = {}
    for name in ('zero', 'shuffled', 'dense'):
        gaps[name] = dict(ndcg=delta(rows['other'][0], rows[name][0]),
                          strict=delta(rows['other'][1], rows[name][1]))
    keys = ('zero', 'shuffled')
    checks = dict(primary=min(gaps[k]['ndcg']['mean'] for k in keys) >= .001,
                  lower=min(gaps[k]['ndcg']['ci'][0] for k in keys) > 0.,
                  strict=gaps['zero']['strict']['mean'] >= .002)
    return dict(stats=stats, gaps=gaps, checks=checks, eligible=all(checks.values()),
                queries=len(rows['zero'][0]), strict_queries=len(rows['zero'][1]),
                short=int((sizes < 10).sum()), homogeneous=int(np.isnan(strict).sum()),
                no_gain=int((np.maximum.reduceat(y, np.r_[0, sizes.cumsum()[:-1]]) == 0).sum()))
