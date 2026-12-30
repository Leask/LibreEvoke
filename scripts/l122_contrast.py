"""Query-only contrast regression and a mass-matched sparse intervention."""

import numpy as np

from l1_encode import check
from l116_moves import geometry


def shared(q, ids, peer, replacement=None):
    """Each distinct opposing intent gets one vote, not one per edge."""
    pair = np.unique(np.sort(peer, axis=1), axis=0)
    check((pair[:, 0] != pair[:, 1]).all(), 'Self comparison')
    i, j = np.vstack((pair, pair[:, ::-1])).T
    count = np.bincount(i, minlength=len(q))
    check((count > 0).all(), 'Missing peer')
    width = int(ids.max()) + 1
    key = np.arange(len(q))[:, None] * width + ids
    check((np.diff(key, axis=1) > 0).all(), 'Unsorted atom identities')
    if replacement is not None:
        j = replacement[j]
    target = j[:, None] * width + ids[i]
    where = np.searchsorted(key.ravel(), target).clip(max=key.size - 1)
    match = (key.ravel()[where] == target) * q.ravel()[where]
    out = np.zeros_like(q, dtype=float)
    np.add.at(out, i, np.minimum(1., match / q[i]))
    return out / count[:, None]


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def regression(x, y, fit, test):
    """Fit query-centered responses without seeing held covariates."""
    a = center(x[fit])
    scale = np.maximum(1.e-6, a.std(axis=(0, 1)))
    a = (a / scale).reshape(-1, len(scale))
    b = center(y[fit]).ravel()
    gram = a.T @ a
    coef = np.linalg.solve(gram + len(a) * .1 * np.eye(len(scale)), a.T @ b)
    return (center(x[test]) / scale) @ coef, coef / scale


def train(q, ids, info, target, blocks, block):
    fit, test = blocks != block, blocks == block
    check(fit.any() and test.any(), 'Empty fold')
    # These statistics are derived from training queries only.
    freq = np.bincount(ids[fit].ravel(), minlength=int(ids.max()) + 1)
    rarity = -np.log1p(freq[ids])
    x = np.concatenate((np.log(q)[:, :, None], info, rarity[:, :, None]), axis=2)
    shuffled = np.random.default_rng(12210 + block).permuted(target, axis=1)
    scores, params = {}, {}
    for key, z, y in (('student', x, target), ('strength', x[:, :, :1], target),
                      ('shuffle', x, shuffled)):
        pred, coef = regression(z, y, fit, test)
        scores[key] = -pred
        params[key] = coef.tolist()
    scores['rarity'] = rarity[test]
    return scores, params


def intervene(q, value):
    """Fill opposite tails of a cost-sorted, integer capacity vector."""
    cap, _, amount, _ = geometry(q)
    check(np.isfinite(value).all(), 'Invalid priority')
    ties = np.random.default_rng(12209).random(q.shape)
    order = np.lexsort((ties, value), axis=1)
    c = np.take_along_axis(cap, order, axis=1)
    check((c.sum(1) >= 2 * amount).all(), 'Insufficient mass')
    limit = amount[:, None]

    def fill(x):
        return np.minimum(x, np.maximum(0., limit - (x.cumsum(1) - x)))

    add = fill(c[:, ::-1])[:, ::-1]
    remove = fill(c)
    check(not np.any((add > 0) & (remove > 0)), 'Overlapping tails')
    delta = np.zeros_like(q)
    np.put_along_axis(delta, order, add - remove, axis=1)
    check(np.allclose(abs(delta).sum(1), 2 * amount, atol=1.e-12, rtol=0), 'Wrong budget')
    check((abs(delta) <= .25 * q).all() and (delta.sum(1) == 0).all(), 'Mass drift')
    w = q + delta
    check((w > 0).all() and np.array_equal(w, w.astype('f2')), 'FP16 drift')
    return w


def priority(q, ids, info, row, block, folds):
    pair = row.reshape(-1, 2)
    check((block[pair[:, 0]] == block[pair[:, 1]]).all(), 'Opposing queries span folds')
    y = shared(q, ids, pair)
    rng = np.random.default_rng(12211)
    # Each peer is replaced by a query from another linked block.
    other = np.arange(len(q))
    for k in np.unique(block):
        other[block == k] = rng.choice(np.flatnonzero(block != k), int((block == k).sum()))
    fake = shared(q, ids, pair, other)
    out = dict(distinct=-y, inverse=y, mismatch=-fake)
    pars = {}
    for k in folds:
        scores, pars[int(k)] = train(q, ids, info, y, block, k)
        for name, values in scores.items():
            out.setdefault(name, np.zeros_like(q))[block == k] = values
    return out, pars
