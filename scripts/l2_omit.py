"""Strict-pair diagnostics with the evaluation endpoints removed first."""

import numpy as np

from l2_metrics import delta
from l2_project import project, target

NAMES = ('zero', 'dense', 'all', 'one', 'neither', 'shuffled')


def solve(x, q, z, t, held, rng=None):
    keep = np.ones(len(t), dtype=bool)
    keep[list(held)] = False
    if keep.sum() < 2:
        return q.copy()
    r = target(z[keep], t[keep])
    if rng is not None:
        r = rng.permutation(r)
    return project(x[keep], r, q)


def win(scores, i, j):
    return float(scores[i] > scores[j]) + .5 * float(scores[i] == scores[j])


def row(x, q, z, t, y, rng, expected):
    if x.shape != (len(y), len(q)) or not (z.shape == t.shape == y.shape):
        raise ValueError('Alignment')
    all_weights = solve(x, q, z, t, ())
    if not np.array_equal(all_weights, expected):
        raise ValueError('Privileged solution mismatch')

    def adjusted(w):
        return z + x @ (w / q - 1.)

    full = adjusted(all_weights)
    omit = [adjusted(solve(x, q, z, t, (i,))) for i in range(len(y))]
    result = []
    for i, j in zip(*np.where(y[:, None] > y), strict=True):
        removed = adjusted(solve(x, q, z, t, (i, j)))
        control = adjusted(solve(x, q, z, t, (i, j), rng))
        single = (win(omit[i], i, j) + win(omit[j], i, j)) / 2
        result.append([win(z, i, j), win(t, i, j), win(full, i, j), single,
                       win(removed, i, j), win(control, i, j)])
    return np.asarray(result, dtype=float).reshape(-1, len(NAMES))


def summary(values, sizes):
    if (sum(sizes) != len(values) or values.shape[1] != len(NAMES)
            or min(sizes) < 1 or not np.isfinite(values).all()):
        raise ValueError('Pair roster')
    means = np.add.reduceat(values, np.r_[0, sizes.cumsum()[:-1]], axis=0) / sizes[:, None]
    per_query = dict(zip(NAMES, means.T, strict=True))
    stats = {k: float(v.mean()) for k, v in per_query.items()}
    gaps = {k: delta(v, per_query['zero']) for k, v in per_query.items() if k != 'zero'}
    gaps['identity'] = delta(per_query['neither'], per_query['shuffled'])
    changes = values - values[:, :1]
    counts = {k: dict(corrected=int((d > 0).sum()), broken=int((d < 0).sum()),
                      gain=float(d.clip(min=0).sum()), damage=float((-d).clip(min=0).sum()))
              for k, d in zip(NAMES, changes.T, strict=True)}
    checks = dict(primary=gaps['neither']['mean'] >= .003,
                  identity=gaps['identity']['mean'] >= .002,
                  lower=min(gaps[k]['ci'][0] for k in ('neither', 'identity')) > 0.)
    return dict(rows=len(sizes), pairs=len(values), stats=stats, gaps=gaps, changes=counts,
                checks=checks, eligible=all(checks.values()))
