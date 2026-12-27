"""A1 proposes one direction. A2 provides features. T labels other groups."""

from itertools import combinations

import numpy as np

from l1_encode import check
from l116_moves import geometry

BLOCKS = list(combinations(range(8), 2))
SEEDS = list(range(11700, 11708))
RIDGE = .10
FOLDS = 5


def partition(db, seed):
    family = db['family']
    bucket = np.random.default_rng(seed).integers(8, size=family.max() + 1)[family]
    a, b = bucket[db['edges'][:, 2:]].T
    b = np.where(a == b, (a + 1) % 8, b)
    lookup = np.full((8, 8), -1, int)
    for i, (u, v) in enumerate(BLOCKS):
        lookup[u, v] = lookup[v, u] = i
    owner = lookup[a, b]
    check((owner >= 0).all(), 'Unassigned reversal')
    return bucket, owner


def pools(db, bucket, owner, seed, k):
    other = sorted(set(range(8)) - set(BLOCKS[k]))
    order = np.random.default_rng(seed * 100 + k).permutation(other)
    role = np.full(8, 3)
    role[order] = np.repeat(np.arange(3), 2)
    labels = role[bucket]
    edges = db['edges'][owner == k, 2:]
    check((labels[edges] == 3).all(), 'B outside held families')
    ids = db['pairs'][:, 1:]
    a, b = labels[ids].T
    which = np.where(a == b, a, -1)
    # Check actual families, including possible repeated product IDs.
    seen = db['family'][edges].ravel()
    for i in range(3):
        ix = np.flatnonzero(which == i)
        current = db['family'][ids[ix]].ravel()
        check(not np.intersect1d(seen, current).size, 'Shared family')
        seen = np.r_[seen, current]
        yield ix


def prepare(q, sample):
    cap, _, limit, _ = geometry(q)
    grid = np.exp2(np.floor(np.log2(q.max(1) * 1.25)) - 10)
    n = np.array([len(s[1]) for s in sample])
    check(all(s[0].start == i and s[0].stop == i + size
              for s, i, size in zip(sample, n.cumsum() - n, n)), 'Query order')
    row = np.repeat(np.arange(len(q)), n)
    x = np.vstack([s[1] for s in sample])
    gap = np.concatenate([s[1] @ w + s[2] for s, w in zip(sample, q)])
    span = np.ptp(x, axis=1)
    live = (span > 0.) & (abs(gap) <= limit[row] * span + 1.e-12)
    return dict(cap=cap, grid=grid, row=row, x=x, gap=gap, span=span, live=live)


def direction(value, cap, grid):
    # At a given endpoint capacity the largest spread is optimal.
    order = np.argsort(-cap, axis=1, kind='stable')
    v = np.take_along_axis(value, order, axis=1)
    c = np.take_along_axis(cap, order, axis=1)
    spread = np.maximum.accumulate(v, 1) - np.minimum.accumulate(v, 1)
    i = np.arange(len(value))
    k = (spread * c).argmax(1)
    size = c[i, k]
    threshold = cap >= size[:, None]
    up = np.where(threshold, value, -np.inf).argmax(1)
    down = np.where(threshold, value, np.inf).argmin(1)
    active = (spread[i, k] > 0.) & (size >= 2. * grid)
    full = np.exp2(np.floor(np.log2(np.maximum(size, grid))))
    return up, down, np.where(active, full, 0.)


def proposal(data, ix):
    idx = ix[data['live'][ix]]
    norm = data['x'][idx] / data['span'][idx, None]
    value = np.zeros_like(data['cap'])
    np.add.at(value, data['row'][idx], norm)
    return direction(value, data['cap'], data['grid'])


def validate(q, cap, grid, move):
    up, down, amount = move
    i = np.arange(len(q))
    check((amount >= 0.).all() and ((up != down) | (amount == 0.)).all(), 'Invalid pair')
    check(((amount / 2.) % grid == 0.).all(), 'Off-grid half step')
    check((amount <= np.minimum(cap[i, up], cap[i, down])).all(), 'Over capacity')
    for step in (.5, 1.):
        w = q.copy()
        w[i, up] += amount * step
        w[i, down] -= amount * step
        check(np.array_equal(w, w.astype('f2')) and (w > 0.).all(), 'FP16 drift')
        check(np.array_equal(w.sum(1), q.sum(1)), 'Mass drift')


def evidence(data, ix, move):
    up, down, size = move
    r, m = data['row'][ix], data['gap'][ix]
    slope = data['x'][ix, up[r]] - data['x'][ix, down[r]]
    delta = size[r] * slope
    span = data['span'][ix]
    norm = np.divide(slope, span, out=np.zeros_like(slope), where=span > 0.)
    live = data['live'][ix]

    def total(weight=None):
        return np.bincount(r, weights=weight, minlength=len(size))

    count = total()
    near = total(live)
    scale = np.maximum(count, 1)
    features = [np.log1p(count), near / scale, total(norm) / scale,
                total(norm * live) / np.maximum(near, 1),
                total(abs(norm) * live) / np.maximum(near, 1)]
    gains, harms = [], []
    for step in (.5, 1.):
        won = m + step * delta > 0.
        gains.append(total(won & (m <= 0.)))
        harms.append(total(~won & (m > 0.)))
        features.extend([gains[-1] / scale, harms[-1] / scale])
    loss = np.column_stack(harms)
    return count, np.column_stack(features), np.column_stack(gains) - loss, loss


def predict(x, y, train, test):
    """Multi-output ridge fitted exclusively on training-cluster statistics."""
    a = x[train]
    center, sd = a.mean(0), a.std(0)
    sd[sd < 1.e-9] = 1.
    z = (a - center) / sd
    penalty = np.eye(z.shape[1]) * (RIDGE * len(a))
    w = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    return ((x[test] - center) / sd) @ w + y.mean(0)


def learn(a, b, target, eligible, block, seed):
    count, _, gain, _ = target
    valid = eligible & (count > 0)
    check(valid.any(), 'No transfer labels')
    y = gain / np.maximum(count[:, None], 1)
    features = np.column_stack([a, b])
    predictions = np.zeros((len(y), 3, 2))
    rng = np.random.default_rng(seed)
    for k in range(FOLDS):
        train = valid & (block != k)
        test = eligible & (block == k)
        if not test.any():
            continue
        check(train.sum() >= 10, 'Too few training queries')
        labels = y[train]
        predictions[test, 0] = predict(features, labels, train, test)
        predictions[test, 1] = predict(a, labels, train, test)
        predictions[test, 2] = predict(features, rng.permutation(labels), train, test)
    check(np.isfinite(predictions).all(), 'Nonfinite prediction')
    zero = np.zeros((*predictions.shape[:2], 1))
    return np.concatenate([zero, predictions], axis=2).argmax(2), predictions


def strict(net, harm):
    # Net wins, then least harm, then least mass. Include no move.
    half, full = net.T
    prefer_full = (full > half) | ((full == half) & (harm[:, 1] < harm[:, 0]))
    return np.where(net.max(1) > 0, 1 + prefer_full, 0)


def decide(data, q, split, block, seed, original):
    a1, a2, t = split
    move = proposal(data, a1)
    validate(q, data['cap'], data['grid'], move)
    up, down, size = move
    _, x, _, _ = evidence(data, a1, move)
    n, z, gain, loss = evidence(data, a2, move)
    target = evidence(data, t, move)
    eligible = (size > 0.) & (n > 0)
    choice, pred = learn(np.column_stack([x, size]), z, target, eligible, block, seed)
    relaxed, _ = learn(np.column_stack([x, size]), z, target, eligible, original, seed)
    valid = eligible & (target[0] > 0)
    return dict(up=up, down=down, size=size, n=n, eligible=eligible, choice=choice,
                rule=strict(gain, loss), pred=pred, valid=valid, relaxed=relaxed,
                changed=valid & (target[2] != 0.).any(1), cross=(abs(gain) + loss).any(1))
