"""Closest non-inverted teacher scores and matched listwise controls."""

import numpy as np
from scipy.optimize import isotonic_regression

ARMS = ('Order', 'Permute', 'Grade')
SEED = 29002


def project(t, y):
    if t.ndim != 1 or t.shape != y.shape or not np.isfinite(t).all() or len(np.unique(y)) < 2:
        raise ValueError('Expected aligned strict list')
    order = np.lexsort((t, y))
    z = np.empty_like(t, dtype=float)
    a = t[order].astype(float)
    v = isotonic_regression(a).x
    # KKT multipliers of x_i <= x_{i+1} are prefix sums of (a - x).
    lam = np.cumsum(a - v)
    if (min(lam) < -1.e-9 or abs(lam[-1]) > 1.e-9 or min(np.diff(v)) < 0.
            or np.max(abs(lam[:-1] * np.diff(v))) > 1.e-9):
        raise ValueError('Invalid isotonic fit')
    z[order] = v
    return z


def targets(t, y, rng):
    order = project(t, y)
    null, grade = order.copy(), order.copy()
    for k in np.unique(y):
        ix = y == k
        null[ix] = rng.permutation(order[ix])
        grade[ix] = order[ix].mean()
    high, low = np.nonzero(y[:, None] > y)
    result = dict(Order=order, Permute=null, Grade=grade)
    for v in result.values():
        if min(v[high] - v[low]) < -1.e-10:
            raise ValueError('Grade inversion')
    return result, [int((t[high] < t[low]).sum()), int((order[high] == order[low]).sum()),
                    len(high), int(np.any(abs(grade - order) > 1.e-10)), int(not np.array_equal(order, null))]


def plan(rows, t, y):
    rng = np.random.default_rng(SEED)
    values = {k: [] for k in ARMS}
    events = []
    for _, a, b in rows:
        item, stats = targets(t[a:b], y[a:b], rng)
        events.append(stats)
        for k in ARMS:
            values[k].append(item[k])
    n, m, pairs, useful, changed = np.sum(events, axis=0).tolist()
    if len(rows) != 199 or min(useful, changed) < 64:
        raise ValueError('Insufficient preference support')
    return values, dict(inverted=n, pooled=m, pairs=pairs, useful=useful, changed=changed)


def error(predictions, goal):
    rows = []
    for z, t in zip(predictions, goal, strict=True):
        if z.shape != t.shape:
            raise ValueError('Unaligned predictions')
        rows.append(.5 * np.var(z.astype(float) - t))
    return float(np.mean(rows))
