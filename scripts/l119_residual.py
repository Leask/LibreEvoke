"""L1.19: learn a correction relative to A1, not a new absolute sign."""

from itertools import permutations

import numpy as np

from l1_encode import check
from l117_steps import FOLDS, RIDGE, proposal, validate
from l118_sign import observe, totals

VIEWS = tuple(permutations(range(3)))
ARMS = ('residual', 'single', 'conditional', 'shuffle')


def witnesses(data, ix, move):
    """Discount shared families; count disjoint reverse witnesses exactly."""
    up, down, mass = move
    row = data['row'][ix]
    delta = mass[row] * (data['x'][ix, up[row]] - data['x'][ix, down[row]])
    gap = data['gap'][ix]
    vote = (gap - delta > 0.).astype(int) - (gap + delta > 0.)
    keep = vote != 0
    n = len(up)
    r, v = row[keep], vote[keep]
    fam = data['families'][ix[keep]]
    # Count a within-family edge only once at its endpoint.
    ids = np.column_stack([np.repeat(r, 2), fam.ravel()])
    _, rank = np.unique(ids, axis=0, return_inverse=True)
    rank = rank.reshape(-1, 2)
    other = rank[rank[:, 0] != rank[:, 1], 1]
    freq = np.bincount(np.r_[rank[:, 0], other])
    weight = 1. / freq[rank].max(axis=1)
    support = totals(r, weight, n)
    balance = totals(r, v * weight, n) / np.maximum(1., support)
    disjoint = np.zeros(n, bool)
    edges = {}
    for j, (a, b) in zip(r[v > 0], fam[v > 0]):
        if a == b or disjoint[j]:
            continue
        previous = edges.setdefault(j, [])
        disjoint[j] = any(a not in pair and b not in pair for pair in previous)
        previous.append((a, b))
    return balance, support, disjoint


def view(data, q, split):
    first, second, third = split
    move = proposal(data, first)
    up, down, mass = move
    a, b, t = [observe(data, s, move) for s in (first, second, third)]
    active = (mass > 0.) & (b['count'] > 0)
    challenge = active & (b['v'] > b['u'])
    balance, support, disjoint = witnesses(data, second, move)
    i = np.arange(len(q))
    x = np.column_stack([
        a['odd'][:, 1:3], b['odd'][:, 1:3],
        np.log1p(a['n']), np.log1p(b['n']),
        np.log(q[i, up] / q[i, down]), balance, np.log1p(support),
        disjoint, challenge, challenge * a['odd'][:, 1],
        challenge * balance,
    ])
    y = (t['v'] - t['u']) / np.maximum(1., t['n'])
    return dict(x=x, y=y, valid=active & (t['n'] > 0), challenge=challenge,
                active=active, local=challenge & disjoint & (balance > 0.),
                up=up, down=down, mass=mass, observed=b['n'])


def fit(x, y, w, test):
    """Equal total weight per source query; the intercept is unpenalized."""
    w = w / w.sum()
    x0, y0 = w @ x, w @ y
    sd = np.sqrt(w @ ((x - x0) ** 2))
    sd[sd < 1.e-9] = 1.
    h = (x - x0) / sd
    gram = (h.T * w) @ h + np.eye(h.shape[1]) * RIDGE
    slope = np.linalg.solve(gram, (h.T * w) @ (y - y0))
    return y0 + ((test - x0) / sd) @ slope


def learn(views, block, rng):
    """All views of the held linked block stay out, even in the placebo."""
    x, y, valid, challenge = (np.stack([v[k] for v in views])
                              for k in ('x', 'y', 'valid', 'challenge'))
    pred = np.zeros((len(ARMS), len(block)))
    sizes = np.zeros((3, FOLDS), int)
    for k in range(FOLDS):
        test = (block == k) & challenge[0]
        train = valid & (block != k)
        masks = (train, train & (np.arange(len(views))[:, None] == 0),
                 train & challenge)
        for j, mask in enumerate(masks):
            counts = mask.sum(0)
            sizes[j, k] = np.count_nonzero(counts)
            if not test.any() or sizes[j, k] < 10:
                continue
            row, col = np.nonzero(mask)
            weights = 1. / counts[col]
            args = weights, x[0, test]
            pred[j, test] = fit(x[mask], y[mask], *args)
            if j == 0:
                label = y[mask].copy()
                cells = 2 * row + challenge[mask]
                for c in np.unique(cells):
                    label[cells == c] = rng.permutation(label[cells == c])
                pred[3, test] = fit(x[mask], label, *args)
    check(np.isfinite(pred).all(), 'Non-finite residual')
    return pred, sizes


def select(data, q, split, block, seed):
    split = tuple(split)
    views = [view(data, q, [split[i] for i in p]) for p in VIEWS]
    pred, sizes = learn(views, block, np.random.default_rng(seed))
    d = views[0]
    out = {k: v for k, v in d.items() if k not in ('x', 'y', 'valid')}
    for a, b in [('up', 'down'), ('down', 'up')]:
        validate(q, data['cap'], data['grid'], (d[a], d[b], d['mass']))
    return dict(**out, pred=pred, sizes=sizes)
