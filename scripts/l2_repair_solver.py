"""Feasibility certificate for constrained sparse impact regression."""

import numpy as np

from l1_encode import check


def linear(w, g):
    """Minimize <s,g> on the normalized factor-ratio polytope."""
    order = np.argsort(g, axis=1, kind='stable')

    def choices(v):
        prefix = np.take_along_axis(v, order, axis=1).cumsum(1)
        return v.sum(1, keepdims=True) + 3. * np.pad(prefix, ((0, 0), (1, 0)))

    k = (choices(g * w) / choices(w)).argmin(1)
    high = np.zeros_like(w, dtype=bool)
    np.put_along_axis(high, order, np.arange(w.shape[1]) < k[:, None], axis=1)
    selected = w * np.where(high, 4., 1.)
    return selected * (w.sum(1, keepdims=True) / selected.sum(1, keepdims=True))


def feasible(w, x):
    np.testing.assert_allclose(w.sum(1), x.sum(1), rtol=1.e-11, atol=1.e-12)
    check((x[w == 0.] == 0.).all() and (x[w > 0.] > 0.).all(), 'Support')
    r = np.divide(x, w, out=np.ones_like(w), where=w != 0.)
    check((r.max(1) <= 4. * r.min(1) + 1.e-10).all(), 'Ratio violation')


def solve(w, h, target, valid, steps=256):
    """h has shape (question, key, slate). All math below uses FP64."""
    check(w.dtype == np.float64 and h.dtype == target.dtype == np.float64, 'Need float64')
    check((w >= 0.).all() and (w.sum(1) > 0.).all() and valid.any(1).all(), 'Nonempty')
    width = valid.sum(1)
    h = h * valid[:, None, :]
    target = np.where(valid, target, 0.)

    def apply(v):
        return np.einsum('bk,bkm->bm', v, h)

    def length(v):
        return np.einsum('bm,bm->b', v, v)

    x = w.copy()
    initial = length(target)
    previous = initial.copy()
    lower = np.zeros_like(previous)
    for _ in range(steps):
        err = apply(x - w) - target
        g = 2. * np.einsum('bm,bkm->bk', err, h)
        direction = linear(w, g) - x
        gap = -np.einsum('bk,bk->b', g, direction)
        bound = length(err) - gap
        lower = np.maximum(lower, bound)
        norm = length(apply(direction))
        scale = np.divide(gap, 2. * norm, out=np.zeros_like(norm), where=norm > 0.).clip(0., 1.)
        x += direction * scale[:, None]
        current = length(apply(x - w) - target)
        tol = 1.e-9 * (initial + 1.)
        check((gap >= -tol).all() and (lower <= current + tol).all()
              and (current <= previous + tol).all(), 'Primal / dual mismatch')
        previous = current
    feasible(w, x)
    np.testing.assert_array_equal(x[initial == 0.], w[initial == 0.])
    return x, np.column_stack([initial, previous, lower]) / width[:, None]


def summarize(err):
    start, end, lower = err.mean(0)
    check(start > 0., 'No corrections')
    return dict(n=len(err), repairs=int((err[:, 0] > 0.).sum()),
                initial=float(start), achieved=float(1. - end / start),
                upper=float(1. - lower / start), final=float(end), lower=float(lower))
