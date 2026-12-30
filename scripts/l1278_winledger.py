"""An exact, signed budget ledger for fixed dual-intent rankings."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1220_pairnoise import grid
from l1276_jointfloor import encode

ARMS = ('joint', 'shuffle', 'bands')
CATEGORIES = ('locked', 'still', 'repair', 'damage', 'escape', 'enter')
FIELDS = ('drop', 'locked', 'stationary', 'even', 'wins', 'net')


def states(m):
    win = np.all(m > 0., axis=1).astype(int)
    return win, win - np.all(m < 0., axis=1)


def invariant(m, radius):
    check((radius >= 0.).all(), 'Invalid bound')
    lo, hi = m - radius, m + radius
    w_lo, p_lo = states(lo)
    w_hi, p_hi = states(hi)
    return (w_lo == w_hi) & (p_lo == p_hi)


def labels(before, after, locked):
    w, p = states(before)
    v, q = states(after)
    dw, dp = v - w, q - p
    check(not ((dw[locked] != 0) | (dp[locked] != 0)).any(), 'Impossible change')
    index = np.select([locked, dw > 0, dw < 0, dp > 0, dp < 0], [0, 2, 3, 4, 5], default=1)
    return index, dw, dp


def components(m, after, temp):
    check(temp > 0., 'Temperature')

    def loss(z):
        return np.logaddexp(0., np.logaddexp(*(-z / temp).T))

    value = loss(m) - loss(after)
    even = .5 * (value + loss(-m) - loss(-after))
    return np.column_stack([value, even, value - even])


def summarize(m, after, radius, temp):
    check((abs(after - m) <= radius).all(), 'Outside capacity')
    locked = invariant(m, radius)
    ix, dw, dp = labels(m, after, locked)
    values = components(m, after, temp)
    groups = {}
    for i, name in enumerate(CATEGORIES):
        mask = ix == i
        parts = values[mask].sum(0) / len(m)
        groups[name] = [int(mask.sum()), int(dw[mask].sum()), int(dp[mask].sum()), *parts.tolist()]
    check(np.allclose(np.array(list(groups.values())).sum(0)[3:], values.mean(0)), 'Accounting')
    w, p = states(after)
    drop, even, _ = values.mean(0)
    total = dict(drop=float(drop), even=float(even), wins=int(w.sum()), net=int(p.sum()),
                 locked=groups['locked'][3], stationary=groups['locked'][3] + groups['still'][3])
    return total, groups, ix


def evaluate(rows, bank, params, temp):
    w, ids, _, d = evidence(rows)
    d *= np.column_stack([rows['target'], -rows['target']]).reshape(-1, 1)
    m = (d * w).sum(1).reshape(-1, 2)
    extremum = grid(ids, w, d[:, :, None])(np.ones(1))
    radius = (d * extremum).sum(1).reshape(-1, 2)
    steps, _ = encode(ids, w, bank, params)
    history, totals = {}, {}
    saved = dict(before=m, radius=radius)
    for name in ARMS:
        after = ((w + steps[name]) * d).sum(1).reshape(-1, 2)
        totals[name], history[name], category = summarize(m, after, radius, temp)
        saved['after_' + name] = after
        saved['category_' + name] = category.astype('i4')
        saved['step_' + name] = steps[name]
    return totals, history, saved


def majority(summary):
    return {k: all(x['drop'] > 0. and x[k] > .5 * x['drop'] for x in summary)
            for k in ('locked', 'stationary', 'even')}
