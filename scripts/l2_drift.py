"""Decompose final sparse query updates without model inference."""

from itertools import permutations

import numpy as np

PARTS = ('common', 'remove', 'insert')


def check_codes(*codes):
    for x in codes:
        if (x.shape != codes[0].shape or not x.has_canonical_format
                or not np.isfinite(x.data).all() or (x.data <= 0).any()):
            raise ValueError('Incompatible sparse query')


def pieces(before, after):
    check_codes(before, after)
    old_shared = before.multiply(after.sign())
    new_shared = after.multiply(before.sign())
    return new_shared - old_shared, old_shared - before, after - new_shared


def hybrids(before, after):
    shifts = pieces(before.astype(float), after.astype(float))
    for mask in range(8):
        x = before.astype(float, copy=True)
        for j, change in enumerate(shifts):
            if mask & (1 << j):
                x += change
        x = x.astype(before.dtype)
        x.eliminate_zeros()
        x.sort_indices()
        check_codes(x)
        if mask == 7 and (x != after).nnz:
            raise ValueError('Inexact endpoint')
        yield x


def margins(outcomes):
    if outcomes.shape[0] != 8 or np.isinf(outcomes).any():
        raise ValueError('Incomplete cube')
    if not np.all(np.isnan(outcomes) == np.isnan(outcomes[0])):
        raise ValueError('Denominator drift')
    result = np.zeros((3,) + outcomes.shape[1:], dtype=float)
    for order in permutations(range(3)):
        start = 0
        for j in order:
            end = start | (1 << j)
            result[j] += (outcomes[end] - outcomes[start]) / 6.
            start = end
    if not np.allclose(result.sum(0), outcomes[7] - outcomes[0], atol=1.e-10, rtol=0., equal_nan=True):
        raise ValueError('Conservation')
    return result


def bracket(full, anchor, price, target):
    """The prefix at anchor cost is exactly anchor, up to zero-work terms."""
    check_codes(full, anchor)
    if (full.multiply(anchor.sign()) != anchor).nnz:
        raise ValueError('Anchor must be unchanged subset')
    if (price.shape != (full.shape[1],) or target.shape != (full.shape[0],)
            or (price < 0).any() or (target < 0).any()):
        raise ValueError('Prices')
    left, right = full.copy(), full.copy()
    p = np.zeros(len(target))
    valid = np.zeros(len(target), dtype=bool)
    active = full.multiply(anchor.sign()).tocsr()
    for i, budget in enumerate(target):
        a, b = full.indptr[i:i + 2]
        ids = full.indices[a:b]
        start, end = active.indptr[i:i + 2]
        kept = np.isin(ids, active.indices[start:end])
        order = np.lexsort((ids, -full.data[a:b], ~kept))
        amount = np.r_[0, np.cumsum(price[ids[order]])]
        valid[i] = amount[-1] >= budget
        last = np.searchsorted(amount, budget, side='right') - 1
        extra = int(valid[i] and amount[last] < budget)
        if extra:
            p[i] = (budget - amount[last]) / (amount[last + 1] - amount[last])
        left.data[a + order[last:]] = 0.
        right.data[a + order[last + extra:]] = 0.
    left.eliminate_zeros()
    right.eliminate_zeros()
    return left, right, p, valid


def bounds(actual, reference, valid):
    if actual.shape != reference.shape or actual.shape != valid.shape:
        raise ValueError('Pairing')
    good = np.isfinite(actual)
    if not np.array_equal(good, np.isfinite(reference)) or not good.any():
        raise ValueError('Outcomes')
    lo = actual - np.where(valid, reference, 1.)
    hi = actual - np.where(valid, reference, 0.)
    return [float(lo[good].mean()), float(hi[good].mean())]
