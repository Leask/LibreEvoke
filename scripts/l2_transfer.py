"""L2.25b: frozen competition, no interpretation of unjudged products."""

import numpy as np

from l2_bridge import ARMS
from l2_metrics import delta


def compare(rows):
    if set(rows) != {'zero', *ARMS}:
        raise ValueError('Incomplete transfer')
    out = {}
    for name, other in rows.items():
        if name == 'Link':
            continue
        out[name] = {}
        for key, x in rows['Link'].items():
            y = other[key]
            if x.shape != y.shape or x.ndim != 1 or not np.array_equal(np.isnan(x), np.isnan(y)):
                raise ValueError('Changed support')
            valid = ~np.isnan(x)
            out[name][key] = delta(x[valid], y[valid])
    return out


def decide(effects, work):
    zero = effects['zero']
    checks = dict(
        centered=max(v['centered']['mean'] for v in effects.values()) < 0.,
        shuffle=effects['Shuffle']['centered']['ci'][1] < 0.,
        raw=zero['mse']['mean'] <= 0.,
        coverage=zero['known']['mean'] >= .002 and zero['known']['ci'][0] > 0.
        and min(v['known']['mean'] for v in effects.values()) > 0.,
        retention=min(zero[k]['mean'] for k in ('ndcg', 'strict')) >= -.002,
        work=all(work['Link'][k] <= work['zero'][k] * 1.02 for k in ('mean', 'p95')))
    return dict(checks=checks, advance=all(checks.values()))
