"""Factor logistic supervision into sign and score-only pressure."""

import numpy as np
from scipy.special import expit

from l1_encode import check


def gradient(rows, base, old, inc, u, v, scale):
    check(scale > 0. and np.isfinite(scale), 'Scale')
    if not len(rows):
        return np.zeros((2, len(u)))
    a, b = rows.T
    w = expit((base[b] - base[a]) / scale)
    weights = np.stack((w, w - .5)) / (scale * len(rows))
    incoming = weights @ (inc[a] - inc[b])
    outgoing = weights @ (old[a] - old[b])
    return incoming[:, v] - outgoing[:, u]


def center(g, u):
    if not len(u):
        return g.copy()
    _, first, back = np.unique(u, return_index=True, return_inverse=True)
    g = g - g[:, first[back]]
    count = np.bincount(u)[u]
    means = np.stack([np.bincount(u, weights=x)[u] / count for x in g])
    return g - means


def similarities(a, b):
    if not len(a):
        return np.zeros(2)
    dot = a @ b
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = dot / norm if norm > 1.e-20 else 0.
    return np.array([cosine, dot / len(a)])


def alignment(left, right, u):
    a, x = center(left, u)
    b, y = center(right, u)
    return np.stack((similarities(a, b),
                     .5 * (similarities(x, b) + similarities(a, y)),
                     similarities(a - x, b - y), similarities(x, y)))


def finite(rows, policy, base, old, inc, u, v, scale):
    """Compare loss on individual moves, not on an averaged query."""
    if not len(rows) or policy is None:
        return np.zeros(3)
    p = policy[0][[1, 3, 4]]
    out = np.zeros(3)
    for start in range(0, len(rows), 256):
        a, b = rows[start:start + 256].T
        margin = (base[a] - base[b])[:, None]
        diff = (inc[a] - inc[b])[:, v] - (old[a] - old[b])[:, u]
        gain = np.logaddexp(0., -margin / scale) - np.logaddexp(0., -(margin + diff) / scale)
        out += p @ gain.sum(0)
    return out / len(rows)


def summarize(records):
    groups, align, effect = zip(*records, strict=True)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    mass = 1. / counts[inverse]

    def agg(x):
        return [np.mean(x, axis=0).tolist(), np.average(x, axis=0, weights=mass).tolist()]

    return dict(n=len(groups), groups=len(counts), align=agg(align), finite=agg(effect))


def screen(full, outside, tables, large):
    vectors = full['align'] + outside['align'][:1]
    angles = all(x > max(0., y) for item in vectors for x, y in zip(item[0], item[1], strict=True))
    values = full['finite'] + outside['finite'][:1]
    loss = all(x > max(0., y, z) for x, y, z in values)
    dual = tables['dual']['arms']
    rank = all(x > y for arm in ('base', 'drop', 'legal', 'same', 'cost')
               for x, y in zip(dual['ties'], dual[arm], strict=True))
    large = large['dual']['arms']
    other = all(dual['ties'][i] - large['ties'][i] > dual['base'][i] - large['base'][i] for i in (0, 1))
    retain = all(tables[k]['arms']['ties'][i] >= tables[k]['arms']['base'][i]
                 for k in ('ordinary', 'agree') for i in (0, 2))
    return dict(direction=angles, loss=loss, rank=rank, outside=other, retain=retain)
