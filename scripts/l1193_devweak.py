"""One two-intent observation per existing DEV dyad."""

import numpy as np

from l1_encode import check


FIELDS = ('units', 'pairs', 'opposed', 'blocked', 'weak', 'removed',
          'available', 'selected', 'strict_first', 'mixed')


def choose(grade):
    """Use the earliest eligible catalog positions; never sort by score."""
    y = np.asarray(grade, float)
    check(y.ndim == 2 and not len(y) % 2 and np.isfinite(y).all(), 'Invalid grades')
    present = y >= 0
    check(np.array_equal(present[::2], present[1::2]), 'Not a shared slate')
    check((present.sum(1) >= 2).all(), 'Short slate')
    i, j = np.triu_indices(y.shape[1], 1)
    valid = (present[:, i] & present[:, j])[::2]
    a = np.sign(y[:, i] - y[:, j])
    product = a[::2] * a[1::2]
    opposed = valid & (product < 0)
    weak = valid & ((a[::2] != 0) ^ (a[1::2] != 0))
    blocked = opposed.any(1)
    usable = weak & ~blocked[:, None]
    row = np.flatnonzero(usable.any(1))
    col = np.argmax(usable[row], axis=1)
    strict_first = a[2 * row, col] != 0
    s = 2 * row + ~strict_first
    t = 2 * row + strict_first
    win = a[s, col] > 0
    left, right = np.where(win, i[col], j[col]), np.where(win, j[col], i[col])
    check((y[s, left] > y[s, right]).all() and (y[t, left] == y[t, right]).all(), 'Order')
    values = (len(valid), valid.sum(), opposed.sum(), blocked.sum(), weak.sum(),
              weak[blocked].sum(), usable.sum(), len(row), strict_first.sum(),
              (usable.any(1) & ((valid & (product > 0)).any(1))).sum())
    return dict(zip(FIELDS, map(int, values), strict=True)), np.c_[s, t, left, right]


def observe(scores, roster):
    check(len(roster) > 0, 'No observations')
    s, t, i, j = roster.T
    a = scores[s, i] - scores[s, j]
    b = scores[t, i] - scores[t, j]
    check(np.isfinite(a).all() and np.isfinite(b).all(), 'Invalid score')
    same = np.sign(a) * np.sign(b) > 0

    def count(x):
        return [int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())]

    return dict(strict=count(a), contrast=count(a - b), same=count((a - b)[same]))
