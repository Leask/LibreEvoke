"""Counterfactual control rays at identical stored movement targets."""

import numpy as np

from l1_encode import check
from l1203_masscurve import LIMIT

ARMS = ('neutral', 'random', 'domestic', 'reverse')
FIELDS = ('ratio', 'error', 'tails', 'w', 'p')
STEPS = 28


def move(w, after):
    return abs(after.astype(float) - w.astype(float)).sum(1)


def match_mass(w, f, beta, target):
    w = w.astype(float)
    check(np.array_equal(w.astype('e'), w) and (w > 0.).all(), 'Not FP16')
    check(target.shape == (len(w),) and (target >= 0.).all(), 'Target')
    norm = np.linalg.norm(beta)
    check(norm > 0. and np.isfinite(norm), 'Direction')
    shift = LIMIT * (f @ (beta / norm))

    def point(t):
        return (w * (1. + t[:, None] * shift)).astype('e')

    lo, hi = np.zeros(len(w)), np.ones(len(w))
    for _ in range(STEPS):
        mid = (lo + hi) * .5
        below = move(w, point(mid)) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    left, right = move(w, point(lo)), move(w, point(hi))
    check((left <= target).all() and (left <= right).all(), 'Nonmonotone')
    t = np.where(abs(right - target) < abs(left - target), hi, lo)
    out = point(t)
    check(np.isfinite(out).all() and (out > 0.).all(), 'Lost support')
    return out, t


def summarize(target, actual):
    check(target.shape == actual.shape and target.sum() > 0., 'Coverage')
    delta = abs(actual - target)
    error = float(delta.sum() / target.sum())
    tails = int((delta > .05 * target).sum())
    return dict(n=len(target), ratio=float(actual.sum() / target.sum()),
                error=error, tails=tails, passed=error <= .01 and tails * 100 <= len(target))


def contrast(table, before):
    current, prior = table['dual']['arms'], before['dual']['arms']
    check(current['bridge'] == prior['bridge'], 'Changed candidate')
    out = {}
    for k in ARMS:
        main = np.array(current['bridge'])
        same = np.array(current[k])
        a = main - same
        out[k] = dict(direction=a.tolist(), rank=bool((a > 1.e-12).all()))
        if k != 'reverse':
            initial = np.array(prior[k])
            b = same - initial
            check(np.allclose(a + b, main - initial), 'Missing movement term')
            out[k]['matched_minus_original'] = b.tolist()
    return out
