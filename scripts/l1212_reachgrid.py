"""Exact upper envelopes for grid-constrained TRAIN score changes."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence

ORDER = ('grid', 'four', 'line', 'keep')


def solve(capacity, gain, limit):
    """Spend up to limit integer transfers, highest minus lowest first."""
    order = np.argsort(gain, kind='stable')
    cap = capacity[order]
    size = int(cap.sum())
    left = min(limit, size // 2)
    check(left >= 0 and (cap >= 0).all(), 'Budget')

    def prefix(c):
        return np.minimum(c, np.maximum(0, left - np.cumsum(c) + c))

    delta = np.zeros_like(cap)
    delta[order] = prefix(cap[::-1])[::-1] - prefix(cap)
    check(not delta.sum() and abs(delta).sum() <= 2 * limit, 'Conservation')
    check((abs(delta) <= capacity).all(), 'Capacity')
    return delta


def bound(w, gap, step):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    room = np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w)
    cap = np.floor(room / unit).astype(np.int64)
    scaled = step / unit
    check(np.array_equal(scaled, np.rint(scaled)), 'Grid')
    check((abs(scaled) <= cap).all() and not step.sum(1).any(), 'Feasible')
    cost = abs(scaled).sum(1)
    check((cost == cost[0]).all(), 'Unequal movement')
    result = unit * solve(cap, gap, int(cost[0]) // 2)
    for after in (w + result, w - result):
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Format')
    return result


def counts(base, after):
    a, b = base > 0., after > 0.

    def changes(x, y):
        return [int(z.sum()) for z in (x, ~x & y, x & ~y, y)]

    return dict(side=changes(a, b), joint=changes(a.all(1), b.all(1)))


def ceilings(base, human, rays, grid):
    gain = np.abs(rays)
    single = base + gain[:, :2].max(1)
    four = base + gain[:, 2:].max(1)
    line = base + abs(human - base)
    keep = np.maximum(base, human)
    best = np.maximum(single, four)
    check((grid >= best).all() and (four >= line).all(), 'Upper bound')
    return dict(grid=grid, four=four, line=line, keep=keep, single=single, union=best, human=human)


def evaluate(data):
    w, _, _, h = evidence(data)
    y = data['target']
    h *= np.column_stack([y, -y]).reshape(-1, 1)
    step = data['step'].astype(float)
    best = np.stack([bound(*r) for r in zip(w, h, step, strict=True)])
    base = (w * h).sum(1)
    rays = (step * h[:, None, :]).sum(2)
    human = data['margin_human'].ravel()
    check(np.array_equal(base, data['margin_base'].ravel()), 'Base')
    check(np.array_equal(2 * base - human, data['margin_reverse'].ravel()), 'Reflection')
    check(np.array_equal(base[:, None] + rays[:, :2] * data['labels'], data['margin_one']), 'One')
    combined = np.concatenate([rays[:, 2:], -rays[:, 2:]], axis=1)
    check(np.array_equal(base[:, None] + combined, data['margin_null']), 'Four')
    grid = ((w + best) * h).sum(1)
    arms = ceilings(base, human, rays, grid)
    result = {k: counts(base.reshape(-1, 2), v.reshape(-1, 2)) for k, v in arms.items()}
    repaired = [result[k]['joint'][1] for k in ORDER]
    check(all(a >= b for a, b in zip(repaired, repaired[1:])), 'Not nested')
    gaps = [a - b for a, b in zip(repaired, repaired[1:])] + repaired[-1:]
    return dict(n=len(y), counts=result, gaps=gaps, missing=bool(2 * gaps[0] > repaired[0])), best
