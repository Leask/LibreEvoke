"""Bidirectional evidence and symmetry-constrained atom preference heads."""

import numpy as np

from l1_encode import check
from l117_steps import FOLDS, RIDGE, predict, proposal, validate

STATES = ('absent', 'missing', 'quiet', 'tie', 'safe', 'harm', 'stay', 'move')


def alternative(cap, move, rng):
    """Uniform legal pair excluding the proposed pair whenever possible."""
    up, down, mass = move
    legal = cap >= mass[:, None]
    slots = np.argsort(~legal, axis=1, kind='stable')
    count = legal.sum(1)
    check((count >= 2).all(), 'Too few legal endpoints')
    i = np.arange(len(mass))
    rank = np.cumsum(legal, axis=1) - 1
    a = np.minimum(rank[i, up], rank[i, down])
    b = np.maximum(rank[i, up], rank[i, down])
    skip = b * (b - 1) // 2 + a
    total = count * (count - 1) // 2
    draw = rng.integers(np.maximum(1, total - 1))
    draw += (draw >= skip) & (total > 1)
    hi, lo = np.tril_indices(cap.shape[1], -1)
    available = (total > 1) & (mass > 0.)
    x = np.where(available, slots[i, lo[draw]], up)
    y = np.where(available, slots[i, hi[draw]], down)
    same = ((x == up) & (y == down)) | ((y == up) & (x == down))
    check(np.array_equal(~same, available), 'Alternative collision')
    return (x, y, mass), available


def totals(row, weight, n):
    return np.bincount(row, weights=weight, minlength=n)


def observe(data, ix, move):
    up, down, mass = move
    row, gap = data['row'][ix], data['gap'][ix]
    slope = data['x'][ix, up[row]] - data['x'][ix, down[row]]
    delta = slope * mass[row]
    plus, minus, old = gap + delta > 0., gap - delta > 0., gap > 0.
    size = len(mass)

    def total(w=None):
        return totals(row, w, size)

    count = total()
    n = total(plus != minus)
    u = total(plus.astype(int) - old)
    v = total(minus.astype(int) - old)
    check((abs(u + v) <= n).all(), 'Inconsistent flips')
    span = data['span'][ix]
    z = np.divide(slope, span, out=np.zeros_like(slope), where=span > 0.)
    live = data['live'][ix]
    near = total(live)
    den = np.maximum(count, 1)
    odd = np.column_stack([total(z) / den, total(z * live) / np.maximum(near, 1),
                           (u - v) / np.maximum(n, 1), (u - v) / den])
    even = np.column_stack([np.log1p(count), np.log1p(n), n / den, total(abs(z)) / den,
                            (u + v) / np.maximum(n, 1), (u + v) / den, abs(odd[:, 1])])
    return dict(count=count, n=n, u=u, v=v, odd=odd, even=even,
                pos=ix[old & ~plus], neg=ix[old & ~minus])


def independent(data, a, b, candidates):
    """Require four distinct families across opposing loss witnesses."""
    out = np.zeros(len(candidates), bool)
    ra, rb = data['row'][a], data['row'][b]
    for j in np.flatnonzero(candidates):
        left = data['families'][a[ra == j]]
        right = data['families'][b[rb == j]]
        out[j] = any(len({p, q, r, s}) == 4 for p, q in left for r, s in right)
    return out


def states(data, mass, b):
    u, v = b['u'], b['v']
    harm = (u < 0) & (v < 0)
    stay = independent(data, b['pos'], b['neg'], harm)
    return np.select([mass == 0., b['count'] == 0, b['n'] == 0, stay, harm,
                      u == v, np.maximum(u, v) <= 0],
                     [0, 1, 2, 6, 5, 3, 4], default=7)


def features(q, move, a, b=None):
    up, down, mass = move
    i = np.arange(len(q))
    ratio = np.log(q[i, up]) - np.log(q[i, down])
    odd = [ratio, a['odd']]
    even = [mass, abs(ratio), a['even']]
    if b is not None:
        odd.extend([b['odd'], a['odd'] * (b['n'][:, None] > 0)])
        even.extend([b['even'], a['odd'] * b['odd']])
    return np.column_stack(odd), np.column_stack(even)


def regress(train_x, test_x, y, train):
    """D is odd, V is even, including when the input order is reversed."""
    x, z = train_x
    other, other_z = test_x
    sd = np.sqrt((x[train] ** 2).mean(0))
    sd[sd < 1.e-9] = 1.
    h = x[train] / sd
    l2 = np.eye(h.shape[1]) * (RIDGE * len(h))
    d = (other / sd) @ np.linalg.solve(h.T @ h + l2, h.T @ y[:, 0])
    # Same centered ridge as L1.17, evaluated on arbitrary endpoint pairs.
    both = np.vstack([z[train], other_z])
    mask = np.arange(len(both)) < len(h)
    v = predict(both, y[:, 1:], mask, ~mask)[:, 0]
    return np.column_stack([d, v])


def learn(xs, target, eligible, block, rng):
    valid = eligible & (target['n'] > 0)
    u, v = target['u'], target['v']
    y = np.column_stack([u - v, u + v]) / np.maximum(target['n'][:, None], 1)
    out = np.zeros((len(y), 4, 2))
    train_sizes = []
    for k in range(FOLDS):
        train = valid & (block != k)
        test = eligible & (block == k)
        train_sizes.append(int(train.sum()))
        if not test.any():
            continue
        check(train.sum() >= 10, 'Insufficient training')
        labels = y[train]
        for j, (a, b) in enumerate(((0, 0), (1, 1), (0, 2), (0, 0))):
            sample = tuple(x[test] for x in xs[b])
            truth = labels if j != 3 else rng.permutation(labels)
            out[test, j] = regress(xs[a], sample, truth, train)
    check(np.isfinite(out).all(), 'Invalid predictions')
    return out, np.array(train_sizes)


def select(data, q, split, block, seed):
    first, second, third = split
    rng = np.random.default_rng(seed)
    move = proposal(data, first)
    alt, available = alternative(data['cap'], move, rng)
    for m in (move, alt):
        validate(q, data['cap'], data['grid'], m)
    a, b, t = [observe(data, ix, move) for ix in (first, second, third)]
    alt_a, alt_b = [observe(data, ix, alt) for ix in (first, second)]
    x = [features(q, move, a, b), features(q, move, a), features(q, alt, alt_a, alt_b)]
    state = states(data, move[2], b)
    pred, train = learn(x, t, state >= 2, block, rng)
    return dict(up=move[0], down=move[1], mass=move[2], alt_up=alt[0], alt_down=alt[1],
                available=available, state=state, pred=pred, train=train,
                evidence=np.column_stack([b[k] for k in ('count', 'n', 'u', 'v')]),
                target=np.column_stack([t[k] for k in ('count', 'n', 'u', 'v')]))
