"""Split source supervision by exact legal crossing opportunity."""

import numpy as np

from l1_encode import check
from l1107_tiepolicy import policies
from l1109_jointgrad import center, gradient, similarities

SEED = 111301
SOURCES = ('reach', 'all', 'far', 'random', 'vote')
RULES = SOURCES + ('base', 'drop', 'same', 'cost')


def horizon(rows, sem, lexical, old, inc, u, v):
    has = np.zeros(len(rows), dtype=bool)
    vote = np.zeros(len(u))
    for start in range(0, len(rows), 256):
        sl = slice(start, start + 256)
        a, b = rows[sl].T
        base = (sem[a] + lexical[a]) - (sem[b] + lexical[b])
        score_a = sem[a, None] - old[a][:, u] + inc[a][:, v] + lexical[a, None]
        score_b = sem[b, None] - old[b][:, u] + inc[b][:, v] + lexical[b, None]
        delta = score_a - score_b
        has[sl] = (np.sign(base[:, None]) != np.sign(delta)).any(1)
        vote += (delta > 0.).sum(0) - (base > 0.).sum()
    return has, vote / max(1, len(rows))


def decompose(rows, base, sem, lexical, old, inc, u, v, scale, seed):
    mask, vote = horizon(rows, sem, lexical, old, inc, u, v)
    n = len(rows)
    count = int(mask.sum())
    sample = np.random.default_rng(seed).choice(n, count, replace=False)

    def direction(subset):
        g = gradient(subset, base, old, inc, u, v, scale)[0]
        return g * (len(subset) / max(1, n))

    near, full, far = [direction(s) for s in (rows[mask], rows, rows[~mask])]
    check(np.allclose(near + far, full, rtol=1.e-10, atol=1.e-13), 'Gradient split')
    g = np.stack((near, full, far, direction(rows[sample]), vote))
    return g, np.array([n, count, n > 0, count > 0, np.any(vote != 0.)], dtype=int)


def witness(g, target, u):
    angles = np.stack([similarities(row, target[-1]) for row in g])
    a, b, c = g[:3]
    energy = np.array([a @ a, b @ b, c @ c, 2 * a @ c]) / max(1, len(u))
    return angles, energy


def align(directions, u):
    a, b = [center(g, u) for g in directions]
    x, v = witness(a, b, u)
    y, w = witness(b, a, u)
    return .5 * (x + y), .5 * (v + w)


def summarize(records):
    groups, angles, energy = zip(*records, strict=True)
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)

    def stats(x):
        return [np.mean(x, axis=0).tolist(), np.average(x, axis=0, weights=1. / counts[index]).tolist()]

    return dict(n=len(groups), groups=len(counts), angles=stats(angles), energy=stats(energy))


def policy(u, df, directions):
    p = np.zeros((len(RULES), len(u)))
    for i, g in enumerate(directions):
        if (g > 0.).any():
            win = g == g.max()
            p[i] = win / win.sum()
    matched = policies(u, df, directions[0])
    if matched is not None:
        p[-3:] = matched[0][[1, 3, 4]]
    return p


def probabilities(rows, sem, lexical, old, inc, u, v, p):
    a, b = rows.T
    before = (sem[a] + lexical[a]) - (sem[b] + lexical[b])
    initial = np.stack((before > 0., before < 0.), axis=1)
    result = np.repeat(initial[:, None, :].astype(float), len(p), axis=1)
    take = p.sum(1) > 0.
    use = p.any(0)
    if not use.any():
        return result
    u, v = u[use], v[use]
    for start in range(0, len(rows), 256):
        sl = slice(start, start + 256)
        a, b = rows[sl].T
        xa, xb = sem[a, None] - old[a][:, u], sem[b, None] - old[b][:, u]
        delta = (xa + inc[a][:, v] + lexical[a, None]) - (xb + inc[b][:, v] + lexical[b, None])
        drop = (xa + lexical[a, None]) - (xb + lexical[b, None])
        for j, sign in enumerate((1., -1.)):
            result[sl, take, j] = (sign * delta > 0.) @ p[take][:, use].T
            if take[-3]:
                result[sl, -3, j] = (sign * drop > 0.) @ p[-3, use]
    return result


def screen(full, outside, tables, large, history):
    views = full['angles'] + outside['angles'][:1]
    signal = all((np.array(x[0]) > np.maximum(0., np.max(x[1:4], axis=0))).all() for x in views)
    dual = tables['dual']['arms']
    rank = all(x > y for arm in RULES[1:] for x, y in zip(dual['reach'], dual[arm], strict=True))
    large = large['dual']['arms']
    other = all(dual['reach'][i] - large['reach'][i] > dual['base'][i] - large['base'][i] for i in (0, 1))
    retain = all(tables[k]['arms']['reach'][i] >= tables[k]['arms']['base'][i]
                 for k in ('ordinary', 'agree') for i in (0, 2))
    cost = sum(z['exposure'][1][0] for z in history.values()) <= 0.
    return dict(direction=signal, rank=rank, outside=other, retain=retain, exposure=cost)
