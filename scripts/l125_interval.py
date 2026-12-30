"""Joint strict-ranking intervals along a one-parameter score line."""

import numpy as np

from l1_encode import check
from l123_bias import balance

CENTERS = np.linspace(0., 1., 101)
RADIUS = .05
FLOOR = .0025


def bounds(start, end):
    check(start.shape == end.shape and start.ndim == 2, 'Panel mismatch')
    check(np.isfinite(start).all() and np.isfinite(end).all(), 'Nonfinite margin')
    delta = end - start
    crossing = np.divide(-start, delta, out=np.zeros_like(delta, dtype=float),
                         where=delta != 0.)
    lo = np.where(delta > 0., crossing, 0.).max(1).clip(0., 1.)
    hi = np.where(delta < 0., crossing, 1.).min(1).clip(0., 1.)
    hi[((delta == 0.) & (start <= 0.)).any(1)] = 0.
    return lo, np.maximum(lo, hi)


def hinge(t, points, weights):
    """Sum weighted positive parts (t - point)+ with a single sort."""
    order = np.argsort(points)
    x, w = points[order], weights[order]
    j = np.searchsorted(x, t)
    return t * np.r_[0., np.cumsum(w)][j] - np.r_[0., np.cumsum(w * x)][j]


def curve(start, end, group):
    w = balance(group)
    lo, hi = bounds(start, end)
    a, b = np.maximum(CENTERS - RADIUS, 0.), np.minimum(CENTERS + RADIUS, 1.)
    t = np.r_[a, b]
    before, after = np.split(hinge(t, lo, w) - hinge(t, hi, w), 2)
    return (after - before) / (b - a)


def select(panels, default):
    """Choose on training rows only; the incumbent is exact, not jittered."""
    choices = []
    base = []
    for left, right, frozen, groups in panels:
        choices.append(curve(left, right, groups))
        base.append(balance(groups) @ (frozen > 0.).all(1))
    delta = np.stack(choices) - np.array(base)[:, None]
    utility = np.array([.75, .25]) @ delta
    utility[delta[1] < -FLOOR] = -np.inf
    best = utility.max()
    if best <= 1.e-10:
        return default, 0.
    ties = CENTERS[utility >= best - 1.e-10]
    return float(ties[np.argmin(abs(ties - default))]), float(best)


def target(rows, shuffle, seed):
    x = rows.copy()
    ptr = x.indptr
    n = np.diff(ptr)
    check((n > 0).all() and (x.data > 0.).all(), 'Invalid support')
    original = x.data.astype(float)
    total = np.add.reduceat(original, ptr[:-1])
    if shuffle:
        rng = np.random.default_rng(seed)
        for a, b in zip(ptr, ptr[1:]):
            rng.shuffle(original[a:b])
        x.data = original
    else:
        x.data = np.repeat(total / n, n)
    check(np.allclose(np.add.reduceat(x.data, ptr[:-1]), total), 'Initial mass drift')
    check((x.data.astype('e') > 0.).all() and np.isfinite(x.data.astype('e')).all(),
          'FP16 support loss')
    return x


def overlap(q, d, pairs):
    """Gather only the nonzero products; row indices refer to judgments."""
    y = []
    for a in range(0, len(pairs), 1024):
        qi, di = pairs[a:a + 1024].T
        hits = q[qi].astype(float).multiply(d[di].astype(float)).tocoo()
        y.append(np.column_stack([a + hits.row, hits.col]))
    row, slot = np.concatenate(y).T
    check(len(row) > 0, 'No overlap')
    return row, slot


def line(q, d, pairs, hits, query, shuffle, seed):
    left, right = (q, d) if query else (d, q)
    goal = target(left, shuffle, seed)
    row, col = hits
    i, j = pairs[row].T if query else pairs[row][:, ::-1].T
    origin = np.asarray(left[i, col], dtype=float).ravel()
    dst = np.asarray(goal[i, col], dtype=float).ravel()
    other = np.asarray(right[j, col], dtype=float).ravel()
    check(np.array_equal(origin, origin.astype('e')), 'Source not FP16')

    def score(step, quantize):
        v = origin + (dst - origin) * np.asarray(step)
        if quantize:
            v = v.astype('e').astype(float)
        return np.bincount(row, v * other, minlength=len(pairs))

    return score
