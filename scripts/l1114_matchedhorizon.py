"""Equal-exposure supervision with exact first moments and sampled policies."""

import numpy as np

from l1_encode import check
from l1109_jointgrad import center, gradient, similarities
from l1113_horizon import horizon

SEED, DRAWS = 111401, 16
KINDS = ('near', 'far', 'mix')
RULES = KINDS + ('allnear', 'allfar', 'allmix', 'replay', 'base')
BATCHES = ('both', 'first', 'second')


def weights(g):
    if not len(g) or not (g > 0.).any():
        return np.zeros_like(g)
    best = g == g.max()
    return best / best.sum()


def sample(rows, arrays, u, v, scale, vote, key):
    sem, lexical, base, old, inc = arrays
    has, _ = horizon(rows, sem, lexical, old, inc, u, v)
    k = min(int(has.sum()), int((~has).sum()))
    p = np.zeros((2, len(RULES), len(u)))
    # Exact expected inner product; two Monte Carlo estimates of cosine.
    result = np.zeros((3, 3))

    def fit(sub):
        return gradient(sub, base, old, inc, u, v, scale)[0]

    full = fit(rows)
    p[:, -2] = weights(full)
    if k:
        ref = center(vote[None], u)[0]
        for j, part in enumerate((rows[has], rows[~has], rows)):
            g = full if j == 2 else fit(part)
            p[:, j + 3] = weights(g)
            result[j, 0] = similarities(center(g[None], u)[0], ref)[1]
            for b in range(2):
                rng = np.random.default_rng([SEED, *key, b, j])
                if k == len(part):
                    p[b, j] = weights(g)
                    result[j, b + 1] = similarities(center(g[None], u)[0], ref)[0]
                    continue
                draws = np.stack([fit(part[rng.choice(len(part), k, replace=False)]) for _ in range(DRAWS)])
                p[b, j] = np.mean([weights(q) for q in draws], axis=0)
                centered = center(draws, u)
                norms = np.linalg.norm(centered, axis=1) * np.linalg.norm(ref)
                values = np.divide(centered @ ref, norms, out=np.zeros(len(draws)), where=norms > 1.e-20)
                result[j, b + 1] = values.mean()
    check((p >= 0.).all() and (p.sum(2) <= 1. + 1.e-10).all(), 'Action mass')
    count = [len(rows), int(has.sum()), int(k > 0), k, int(k > 0 and np.any(vote != 0.))]
    return np.concatenate((p.mean(0, keepdims=True), p)), result, np.array(count)


def outcomes(rows, sem, lex, old, inc, u, v, p):
    a, b = rows.T
    base = sem[a] + lex[a] - (sem[b] + lex[b])
    initial = np.stack((base > 0., base < 0.), axis=1)
    keep = 1. - p.sum(2)
    keep[np.abs(keep) < 1.e-12] = 0.
    prob = initial[:, None, None, :] * keep[None, :, :, None]
    live = p.any((0, 1))
    if not live.any():
        return prob
    u, v = u[live], v[live]
    mix = p[:, :, live].reshape(-1, len(u))
    for start in range(0, len(rows), 256):
        sl = slice(start, start + 256)
        i, j = rows[sl].T
        x = sem[i, None] - old[i][:, u] + inc[i][:, v] + lex[i, None]
        y = sem[j, None] - old[j][:, u] + inc[j][:, v] + lex[j, None]
        for r, test in enumerate((x > y, x < y)):
            prob[sl, :, :, r] += (test @ mix.T).reshape(len(i), *p.shape[:2])
    return prob


def summary(records):
    groups, data = zip(*records, strict=True)
    _, ids, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return dict(n=len(groups), groups=len(counts), avg=np.mean(data, axis=0).tolist(),
                macro=np.average(data, axis=0, weights=1. / counts[ids]).tolist())


def assess(full, outside, tables, large, history):
    views = [np.array(v) for v in (full['avg'], full['macro'], outside['avg'])]
    result = {}
    for i, arm in enumerate(KINDS[:2]):
        rivals = [1 - i, 2]
        align = all((x[i] > np.maximum(0., x[rivals].max(0))).all() for x in views)
        wins = retain = other = cost = True
        for j, batch in enumerate(BATCHES):
            t = tables[batch]
            dual = t['dual']['arms']
            big = large[batch]['dual']['arms']
            wins &= all(x > y for key in (KINDS[1 - i], 'mix', 'base')
                        for x, y in zip(dual[arm], dual[key], strict=True))
            other &= all(dual[arm][k] - big[arm][k] > dual['base'][k] - big['base'][k] for k in (0, 1))
            retain &= all(t[k]['arms'][arm][l] >= t[k]['arms']['base'][l]
                          for k in ('ordinary', 'agree') for l in (0, 2))
            cost &= sum(z['exposure'][1][j][i] for z in history.values()) <= 0.
        result[arm] = dict(direction=align, rank=wins, outside=other, retain=retain, exposure=cost)
    return result
