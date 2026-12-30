"""Exact paired sign and gate controls at fixed visible budgets."""

import numpy as np

from l1_encode import check

NAMES = ('ordinary', 'dual', 'net', 'agree')
ARMS = ('actual', 'sign', 'gate')
SCOPES = ('all', 'linked', 'outside', 'outside_linked')


def visibility(keys, take, scores):
    da = keys[take, 1]
    old, forced, chosen = (scores[k][take] for k in ('live', 'disagree', 'effect'))
    visible = np.unique(da[forced != old])
    active = np.unique(da[chosen != old])
    check(np.isin(active, visible).all(), 'Gate without visible action')
    check(np.array_equal(chosen, np.where(np.isin(da, active), forced, old)), 'Mixed assignment')
    return len(visible), len(active)


def random_gate(n, m):
    check(0 <= m <= n and n >= 2, 'Visible budget')
    p = m / n
    both = m * (m - 1) / (n * (n - 1))
    return p, both


def value(left, right, first, dual):
    table = np.where(first, left, right)
    gap = table[:, ::2] - table[:, 1::2]
    win = (gap > 0.).all(1).astype(float)
    if dual:
        return np.c_[win, win - (gap < 0.).all(1)]
    return win[:, None]


def decompose(first, dual, base, signed, inverse, forced, n, m):
    p, both = random_gate(n, m)
    zero = value(base, base, first, dual)

    def change(a, b):
        return value(a, b, first, dual) - zero

    def single(x):
        return .5 * (change(x, base) + change(base, x))

    direct = single(signed)
    flip = sum(change(a, b) for a in (signed, inverse) for b in (signed, inverse)) / 4.
    one = single(forced)
    gated = both * change(forced, forced) + 2. * (p - both) * one
    return {'actual': (direct, change(signed, signed)),
            'sign': (.5 * (direct + single(inverse)), flip),
            'gate': (p * one, gated)}


def reduce_rows(rows, keys, scores, dual, weights, n, m):
    out = {name: np.zeros((2, 4, 2 if dual else 1)) for name in ARMS}
    for start in range(0, len(rows), 8192):
        sl = slice(start, start + 8192)
        pair = rows[sl]
        doc = keys[pair, 1]
        first = doc == doc[:, :1]
        check((doc[:, 0] != doc[:, 1]).all(), 'Self comparison')
        check((first | (doc == doc[:, 1:2])).all(), 'More than two items')
        args = [scores[k][pair] for k in ('live', 'effect', 'effect_reverse', 'disagree')]
        items = decompose(first, dual, *args, n, m)
        for arm, modes in items.items():
            for j, values in enumerate(modes):
                out[arm][j] += weights[sl].T @ values
    return out


def screen(summary):
    flags = {}
    for k in ('sign', 'gate'):
        gap = np.array(summary['actual']) - np.array(summary[k])
        flags[k] = []
        for j in range(2):
            lift = gap[j, :, 1:3]
            actual = np.array(summary['actual'])[j, :, 1:3]
            flags[k].append(dict(advantage=bool((lift > 1.e-12).all()),
                                 useful=bool((np.minimum(lift, actual) > 1.e-12).all())))
    return flags
