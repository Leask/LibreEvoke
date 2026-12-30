"""Paired win accounting without changing the evaluation population."""

import numpy as np

from l1_encode import check

ARMS = ('lexical', 'grid', 'document', 'slack')


def axes(m):
    x, y = m.T.astype(np.longdouble)
    a, b = x + y, abs(x - y)
    win = (m > 0.).all(1)
    check(np.array_equal(a > b, win), 'Nonrepresentable margin')
    return a, b


def split(m, n):
    a, b = axes(m)
    c, d = axes(n)
    base, new = (a > b).astype(int), (c > d).astype(int)
    total = .5 * ((c > b).astype(int) - base + new - (a > d))
    return total, new - base - total


def influence(link):
    check(len(link) > 1, 'Too few links')
    total = link.sum()
    loo = (total - link) / (len(link) - 1)
    need = 0
    if total < -1.e-12:
        rest = total - np.cumsum(np.sort(link))
        possible = np.flatnonzero(rest[:-1] >= -1.e-12)
        need = int(possible[0] + 1) if possible.size else None
    return dict(lo=float(loo.min()), hi=float(loo.max()), need=need)


def analyze(margins, group, links):
    ids, ix, n = np.unique(group, return_inverse=True, return_counts=True)
    _, cid, sizes = np.unique(links[ids], return_inverse=True, return_counts=True)
    check(all(x.shape == (len(group), 2) and np.isfinite(x).all()
              for x in margins.values()), 'Paired margins')
    l, g, d, s = ((margins[k] > 0.).all(1).astype(int) for k in ARMS)
    delta = s - l
    grid = .5 * (g - l + s - d)
    mean, gap = split(margins['lexical'], margins['slack'])
    check(np.array_equal(mean + gap, delta), 'Axes')
    values = dict(delta=delta, grid=grid, context=delta - grid,
                  interaction=s - g - d + l, total=mean, imbalance=gap)
    for k, sign in [('gain', 1), ('loss', -1)]:
        changed = delta == sign
        values[k] = changed
        values[k + '_grid'] = changed & (g == s)
        values[k + '_doc'] = changed & (d == s)
        values[k + '_both'] = changed & (g == s) & (d == s)
    stats = {}
    for key, v in values.items():
        comp = np.bincount(ix, v) / n
        link = np.bincount(cid, comp) / sizes
        stats[key] = [float(v.sum()), float(comp.mean()), float(link.mean())]
    change = np.bincount(ix, delta) / n
    link = np.bincount(cid, change) / sizes
    cov = np.mean((n - n.mean()) * (change - change.mean())) / n.mean()
    check(abs(delta.mean() - change.mean() - cov) < 1.e-12, 'Covariance')
    bands = []
    bucket = np.searchsorted([4, 16, 64], n)
    for j in range(4):
        use = bucket == j
        y = change[use]
        part = delta[use[ix]]
        bands.append(dict(groups=int(use.sum()), n=len(part),
                          up=int((y > 0.).sum()), down=int((y < 0.).sum()),
                          gain=int((part > 0).sum()), loss=int((part < 0).sum()),
                          comp=float(y.sum() / len(n)),
                          linked=float((y / sizes[cid[use]]).sum() / len(sizes))))
    return dict(stats=stats, cov=float(cov), bands=bands, leverage=influence(link))


def trace(db, paired, scores, mask):
    out = {}
    for name, rows in [('dual', db['dual']), ('agree', paired['agree'][0])]:
        ix = rows[mask[rows[:, 0]]]
        check(mask[ix].all(), 'Fold')
        m = {k: v[ix[:, ::2]] - v[ix[:, 1::2]] for k, v in scores.items()}
        out[name] = analyze(m, db['group'][ix[:, 0]], db['links'])
    return out
