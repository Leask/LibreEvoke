"""Exact finite bounds for query-local equivariant two-sign rules."""

from fractions import Fraction
from itertools import product

import numpy as np

from l1_encode import check
from l1285_localchoice import expected

ARMS = ('first', 'second')
FIELDS = ('human', 'native', 'opposite', 'fair', 'ceiling', 'gap')
ORBIT = ('agree', 'disagree', 'native_only', 'human_only')
BOX = tuple(product((-1, 1), repeat=4))


def envelope(p, v, floor):
    """Maximize p.x on a four-cube and on its halfspace clipping."""
    def dot(x, y):
        return sum(int(a) * int(b) for a, b in zip(x, y, strict=True))

    maximum = sum(abs(int(a)) for a in p)
    best = None
    for corner in BOX:
        value, level = dot(p, corner), dot(v, corner)
        if level < floor:
            continue
        best = max(best, Fraction(value)) if best is not None else Fraction(value)
        for j, direction in enumerate(corner):
            cost = 2 * direction * int(v[j])
            if level - cost < floor:
                lost = Fraction(2 * direction * int(p[j]) * (level - floor), cost)
                best = max(best, value - lost)
    return maximum, best


def orbit_masks(h, b):
    return (h * b > 0, h * b < 0, (h == 0) & (b != 0), (h != 0) & (b == 0))


def coefficients(state, h, b):
    count = len(state)
    left, right = state.astype(np.int64).transpose(1, 0, 2)
    check(np.array_equal(left % 3 == 1, right % 3 == 1), 'Tie changed')
    active = (left % 3 != 1).sum(0)
    peer = active.reshape(-1, 2)[:, ::-1].reshape(-1)
    canonical = np.where(b != 0, b, h)
    # Both objectives have common denominator 4 * count**2.
    gain = (left % 3 - right % 3) * canonical * peer
    teacher = (left // 3 - right // 3) * canonical * (2 * count)
    masks = orbit_masks(h, b)
    return tuple([int(x[m].sum()) for m in masks] for x in (gain, teacher))


def inspect(state, signs, base):
    h, b = signs.transpose(2, 0, 1)
    negate = np.where(h * b < 0, h, np.where(h * b > 0, -h, -b))
    check(np.array_equal(negate, -b), 'Negative native')
    rules = dict(human=h, native=b, opposite=-b, reverse=-h, fair=np.zeros_like(h))
    values = {k: expected(state, x).sum(0).tolist() for k, x in rules.items()}
    values['unchanged'] = expected(np.stack([base, base])[None], np.zeros_like(base)[None]).sum(0).tolist()
    p, v = coefficients(state, h, b)
    scale = 4 * len(state) ** 2
    _, net, priv = values['fair']
    req = int(max(0., values['unchanged'][2] - priv) * scale)
    maximum, bound = envelope(p, v, req)
    for name, weight in [('human', (1, -1, 0, 1)), ('native', (1, 1, 1, 0))]:
        for metric, coef in [(1, p), (2, v)]:
            predicted = sum(x * y for x, y in zip(weight, coef, strict=True))
            check(predicted == (values[name][metric] - values['fair'][metric]) * scale,
                  'Control decomposition')
    ceiling = net + maximum / scale
    gap = ceiling - max(x[1] for x in values.values())
    summary = dict(values=values, scale=scale, p=p, v=v, required=req,
                   clipped=None if bound is None else str(Fraction(net) + bound / scale))
    return dict(human=values['human'][1], native=values['native'][1], opposite=values['opposite'][1],
                fair=net, ceiling=ceiling, gap=gap), summary


def run_site(frozen, signs, base):
    history, tables = {}, {}
    for k, states, choices in zip(ARMS, frozen, signs, strict=True):
        history[k], tables[k] = inspect(states, choices, base)
    return dict(learned=history, tables=tables, room=all(h['gap'] > 0 for h in history.values()))
