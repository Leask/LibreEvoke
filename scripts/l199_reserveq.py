"""Exact, comparison-specific support bounds; not an encoder."""

import numpy as np

from l1_encode import check

LIMITS = (1, 4)


def reserve(scores, original, floor):
    check(np.isfinite(scores).all() and np.all(scores >= 0.), 'Invalid scores')
    ids = np.flatnonzero(scores > 0.)
    ids = ids[np.lexsort((ids, -scores[ids]))]
    overlap = len(np.intersect1d(ids[:64], original))
    tail = ids[64:128]
    tail = tail[(~np.isin(tail, original)) & (scores[tail] <= floor)]
    return tail, overlap


def best(outgoing, incoming, available, limit):
    check(len(outgoing) == len(incoming) == len(available), 'Length')
    check(0 < limit <= min(outgoing.shape[1], incoming.shape[1]), 'Budget')
    check(((0 <= available) & (available <= incoming.shape[1])).all(), 'Availability')
    cut = -np.sort(outgoing, axis=1)[:, :limit]
    valid = np.arange(incoming.shape[1])[None, :] < available[:, None]
    add = np.sort(np.where(valid, incoming, -np.inf), axis=1)[:, ::-1][:, :limit]
    drop = np.cumsum(cut, axis=1)
    swap = np.cumsum(cut + add, axis=1)
    return tuple(np.maximum(0., x.max(axis=1)) for x in (drop, swap))


def screen(rows, qi, base, outgoing, incoming, available, group):
    a, b = rows[:, ::2], rows[:, 1::2]
    check(np.array_equal(qi[a], qi[b]), 'Different queries')
    margin = base[a] - base[b]
    before = margin > 0.
    wins = before.all(1)
    result = dict(n=len(rows), base=int(wins.sum()))
    for limit in LIMITS:
        lifted = np.zeros((2, *margin.shape))
        for start in range(0, len(rows), 4096):
            s = slice(start, start + 4096)
            i, j = a[s].ravel(), b[s].ravel()
            gains = best(outgoing[i] - outgoing[j], incoming[i] - incoming[j],
                         available[qi[i]], limit)
            lifted[:, s] = np.stack(gains).reshape(2, len(a[s]), -1)
        bound = margin + lifted
        up = (before | (bound > 1.e-10)).all(2)
        drop, swap = up
        new = swap & ~drop
        near = (~before) & (np.abs(bound) <= 1.e-10) & (lifted > 0.)
        check(np.all(up[:, wins]), 'No-op lost')
        result[str(limit)] = dict(drop=int(drop.sum()), swap=int(swap.sum()),
                                  extra=int(new.sum()), lost=int((drop & ~swap).sum()),
                                  near=int(near.sum()), groups=len(np.unique(group[a[new, 0]])),
                                  sides=int(((bound[1] > 1.e-10) & ~before).sum()))
    return result
