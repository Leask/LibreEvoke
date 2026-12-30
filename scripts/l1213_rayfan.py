"""Exhaust the ordering regions of a two-source linear direction."""

from fractions import Fraction

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1212_reachgrid import counts

NAMES = ('regular', 'fan', 'positive', 'human_fan')


def integer_axis(h):
    x = h * 2. ** 24
    check(np.array_equal(x, np.rint(x)), 'Not FP16 differences')
    x = x.astype(np.int64)
    return x // max(int(np.gcd.reduce(x)), 1)


def slopes(a, b):
    """(denominator, numerator, regular); include B as (0, 1)."""
    i, j = np.triu_indices(len(a), 1)
    da, db = a[i] - a[j], b[j] - b[i]
    events = {Fraction(0)}
    events.update(Fraction(x, y) for x, y in zip(da.tolist(), db.tolist(), strict=True) if y)
    edges = sorted(events)
    for r in edges:
        yield r.denominator, r.numerator, int(r == 0)
    for l, r in zip(edges[:-1], edges[1:], strict=True):
        yield l.denominator + r.denominator, l.numerator + r.numerator, 1
    for r in (edges[0] - 1, edges[-1] + 1):
        yield r.denominator, r.numerator, 1
    yield 0, 1, 1


def priorities(a, b, coef):
    # Coefficients and responses fit separately, their products may not.
    size = sum(int(abs(v).max()) * int(abs(coef[:, k]).max()) for k, v in enumerate((a, b)))
    c = coef.astype(object) if size > np.iinfo(np.int64).max else coef
    return c[:, :1] * a + c[:, 1:2] * b


def changes(rank, cap, amount, ids, gap):
    """Return the exact target change for every feasible priority order."""
    initial = np.argsort(ids)
    order = initial[np.argsort(rank[:, initial], kind='stable')]
    room = cap[order]

    def take(c):
        return np.minimum(c, np.maximum(0, amount - np.cumsum(c, axis=1) + c))

    lo = take(room)
    hi = take(room[:, ::-1])[:, ::-1]
    row = np.arange(len(order))
    last = order[row, len(cap) - 1 - np.argmax(lo[:, ::-1] > 0, axis=1)]
    first = order[row, np.argmax(hi > 0, axis=1)]
    valid = rank[row, last] < rank[row, first]
    value = ((hi - lo) * gap[order]).sum(1)
    return np.where(valid, value, 0.), valid


def options(w, ids, source, y, gap, moved):
    a, b = map(integer_axis, source)
    coef = np.array(list(slopes(a, b)), dtype=np.int64)
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(w * .25, np.exp2(np.frexp(w)[1]) - w) / unit).astype(int)
    amount = int(moved / (2 * unit))
    check(2 * unit * amount == moved and amount > 0 and cap.sum() >= 2 * amount, 'Budget')
    values, valid = changes(priorities(a, b, coef), cap, amount, ids, gap * unit)
    regular = coef[:, 2] == 1
    exposed = (coef[:, 1] * int(y[0] * y[1]) >= 0) | (coef[:, 0] == 0)
    human = np.where(coef[:, 0] == 0, y[1], y[0]) * values

    def maximum(x, use):
        return x[use].max(initial=0.)

    result = [maximum(abs(values), regular), abs(values).max(),
              maximum(human, regular & exposed), maximum(human, exposed)]
    return np.array(result), len(values), int(valid.sum())


def evaluate(data, best):
    w, ids, source, h = evidence(data)
    y = data['target']
    h *= np.column_stack([y, -y]).reshape(-1, 1)
    base = (w * h).sum(1)
    grid = ((w + best) * h).sum(1)
    check(np.array_equal(base, data['margin_base'].ravel()) and (grid >= base).all(), 'Grid')
    four = np.maximum(base, data['margin_null'].max(1))
    one = data['margin_one']
    union = np.maximum(four, base + abs(one - base[:, None]).max(1))
    positive = np.maximum.reduce([base, data['margin_human'].ravel(), one.max(1)])
    limit = np.stack([union, union, positive, positive], axis=1)
    direct = np.zeros_like(limit)
    seen = np.zeros((len(base), 2), dtype=np.int64)
    eligible = (base <= 0.) & (grid > 0.)
    for q in np.flatnonzero(eligible):
        moved = abs(data['step'][q, 0].astype(float)).sum()
        direct[q], seen[q, 0], seen[q, 1] = options(w[q], ids[q], source[q], data['labels'][q], h[q], moved)
    direct += base[:, None]
    result = np.maximum(limit, direct)
    check((result <= grid[:, None]).all(), 'Outside grid')
    check((result[:, :2] >= result[:, 2:]).all() and (result[:, 1::2] >= result[:, ::2]).all(), 'Nesting')
    arms = dict(grid=grid, four=four, union=union, signed_human=positive)
    arms.update(zip(NAMES, result.T, strict=True))
    stats = {k: counts(base.reshape(-1, 2), v.reshape(-1, 2)) for k, v in arms.items()}
    repaired = [stats[k]['joint'][1] for k in ('four', 'union', 'regular', 'fan', 'grid')]
    gaps = np.diff(repaired)
    check((gaps >= 0).all(), 'Repairs')
    extra = int(((union > 0.) & (direct[:, 1] <= 0.) & eligible).sum())
    info = dict(n=len(y), eligible=int(eligible.sum()), counts=stats, gaps=gaps.tolist(),
                old_only=extra, orders=seen.sum(0).tolist(), limited=bool(2 * gaps[-1] >= gaps.sum() > 0))
    return info, np.column_stack([base, grid, four, union, positive, direct, seen])
