"""Exact fixed-cardinality gate expectations for joint strict wins."""

import numpy as np

from l1_encode import check

RULES = ('base', 'gate', 'full', 'rate', 'supply', 'choices', 'savings', 'query')


def bucket(x):
    check((x >= 0.).all(), 'Negative bucket')
    return np.frexp(x)[1]


def assignment(eligible, gate, keys):
    """Return activation probabilities and within-stratum population."""
    check(not (gate & ~eligible).any(), 'Gate outside eligibility')
    out = np.zeros(len(eligible))
    group = np.full(len(out), -1, int)
    size = np.ones(len(out), int)
    if eligible.any():
        _, back, count = np.unique(keys[eligible], axis=0, return_inverse=True, return_counts=True)
        group[eligible] = back
        size[eligible] = count[back]
        quota = np.bincount(back, weights=gate[eligible])
        out[eligible] = quota[back] / count[back]
    check(np.isclose(out.sum(), gate.sum()), 'Cardinality')
    return out, group, size


def designs(data):
    eligible, on = data[:, 0].astype(bool), data[:, 1].astype(bool)
    unit = np.arange(len(on))
    features = np.column_stack((unit % 2, bucket(data[:, 2]), bucket(data[:, 3]),
                                bucket(np.maximum(0., -data[:, 4]))))
    for flag in (np.zeros_like(on), on, eligible):
        yield flag.astype(float), unit, np.ones(len(unit), int)
    for k in range(1, 5):
        yield assignment(eligible, on, features[:, :k])
    yield assignment(eligible, on, (unit // 2)[:, None])


def joint(unit, before, after, design):
    """All sides share the same strict test, win or loss."""
    prob, group, n = design
    a = prob[unit]
    change = after - before
    mean = before + change * a[..., None]
    if unit.shape[1] == 1:
        return mean[:, 0]
    i, j = unit.T
    check((i // 2 != j // 2).all(), 'Shared query')
    same = (group[i] == group[j]) & (group[i] >= 0)
    check((n[i[same]] > 1).all(), 'Singleton collision')
    covariance = np.zeros(len(i))
    p = prob[i[same]]
    covariance[same] = -p * (1. - p) / (n[i[same]] - 1)
    out = mean[:, 0] * mean[:, 1] + covariance[:, None] * change[:, 0] * change[:, 1]
    check(np.isfinite(out).all() and out.min(initial=0.) >= -1.e-9, 'Probability')
    return out


def inventory(data, design):
    p = design[0]
    uncertain = (p > 0.) & (p < 1.)
    return dict(active=int(round(p.sum())), movable=int(uncertain.sum()),
                replaced=float(p[data[:, 1] == 0].sum()),
                train=float(p @ data[:, 4]), held=float(p @ data[:, 5]))


def screen(tables, big, history):
    dual = tables['dual']['arms']
    rivals = [arm for arm in RULES if arm not in ('full', 'gate')]
    rank = all(x > y + 1.e-8 for arm in rivals for x, y in zip(dual['gate'], dual[arm], strict=True))
    outside = all(dual['gate'][j] - big['gate'][j] > dual[arm][j] - big[arm][j] + 1.e-8
                  for arm in rivals for j in (0, 1))
    keep = all(tables[k]['arms']['gate'][j] >= tables[k]['arms']['base'][j] - 1.e-10
               for k in ('ordinary', 'agree') for j in (0, 2))
    cost = all(sum(h['budget']['gate'][k] for h in history.values()) <= 0 for k in ('train', 'held'))
    return dict(rank=rank, outside=outside, retain=keep, exposure=cost)
