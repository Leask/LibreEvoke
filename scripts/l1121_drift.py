"""Signed three-factor accounting of score interventions, no labels."""

from itertools import permutations

import numpy as np

from l1_encode import check


def action(cube):
    """Attribute mean increments across paths, then project onto drift."""
    change = cube[7] - cube[0]
    parts = np.zeros((3,) + change.shape)
    for order in permutations(range(3)):
        prev = 0
        for j in order:
            new = prev | (1 << j)
            parts[j] += (cube[new] - cube[prev]) / 6.
            prev = new
    check(np.allclose(parts.sum(0), change, rtol=0., atol=1.e-12), 'Path residual')
    return parts


def measure(cube):
    old, new = cube[0], cube[7]
    err = new - old
    parts = action(cube)
    source = abs(old)
    return dict(rows=len(old), energy=float(np.square(old).sum()),
                after=float(np.square(new).sum()), cross=float((old * new).sum()),
                drift=float(np.square(err).sum()), fixed=float(np.square(cube[6] - old).sum()),
                map=float((parts[0] * err).sum()), coef=float((parts[1] * err).sum()),
                context=float((parts[2] * err).sum()), mass=float(source.sum()),
                reversed=float(source[old * new < 0.].sum()),
                vanished=float(source[new == 0.].sum()))


def migration(x, y, slots, mass):
    check(x.shape == y.shape and (mass > 0.).all(), 'Matches')
    out = dict(slots=len(x), mass=float(mass.sum()))
    for k, mask in [('cell', x != y), ('df', x // 3 != y // 3), ('size', x % 3 != y % 3)]:
        out[k] = int(mask.sum())
        out[k + '_mass'] = float(mass[mask[slots]].sum())
    return out


def comparisons(rows, take):
    lookup = np.full(len(take), -1)
    lookup[take] = np.arange(take.sum())
    idx = lookup[rows[take[rows[:, 0]]]]
    check(len(idx) and (idx >= 0).all(), 'Panel split')
    return idx.reshape(-1, 2)


def switches(hit, slots, band, left, right, n):
    row, _, alpha, _ = hit
    values = alpha.astype(float) * (right[slots].astype(float) - left[slots])
    return np.bincount(row * 9 + band[slots], values, minlength=9 * n).reshape(n, 9)


def combine(records):
    out = {}
    for field in records[0]:
        totals = {k: sum(r[field][k] for r in records) for k in records[0][field]}
        if field == 'migration':
            out[field] = {k: [totals[k] / totals['slots'], totals[k + '_mass'] / totals['mass']]
                          for k in ('cell', 'df', 'size')}
            continue
        t = totals
        check(min(t['drift'], t['energy'], t['after'], t['mass']) > 0., 'No signal')
        shares = [t[k] / t['drift'] for k in ('map', 'coef', 'context')]
        check(abs(sum(shares) - 1.) < 1.e-10, 'Attribution')
        out[field] = dict(rows=t['rows'], cosine=t['cross'] / (t['energy'] * t['after'])**.5,
                          relative=(t['drift'] / t['energy'])**.5, shares=shares,
                          reduction=1. - t['fixed'] / t['drift'],
                          reversed=t['reversed'] / t['mass'], vanished=t['vanished'] / t['mass'])
    return out
