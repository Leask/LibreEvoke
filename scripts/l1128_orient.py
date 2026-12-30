"""Orient fixed directions and equalize training margin movement."""

import numpy as np
from scipy.special import expit

from l1_encode import check
from l123_bias import balance
from l1124_softcells import shares

NAMES = ('doc_all', 'doc_core', 'query_all', 'query_core', 'scale')
ARMS = ('lexical',) + tuple(k + suffix for k in NAMES for suffix in ('', '_neg'))


def metric(rows, groups, base, rms=None):
    i, j = rows.T
    w = balance(groups[i])
    margin = base[i] - base[j]

    def norm(x):
        return float(np.sqrt(w @ np.square(x[i] - x[j])))

    unit = norm(base) if rms is None else rms
    check(unit > 0., 'No scale')
    pressure = w * expit(-margin / unit)

    def slope(x):
        return float(pressure @ (x[i] - x[j]) / unit)

    return norm, slope, unit


def orient(columns, norm, slope):
    radii = {k: norm(x) for k, x in columns.items()}
    target = .5 * min(radii.values())
    check(target > 1.e-12 and np.isfinite(target), 'Degenerate')
    out = {}
    for key, x in columns.items():
        raw = slope(x)
        step = np.copysign(target / radii[key], raw)
        check(raw != 0. and abs(step) <= .5, 'Direction')
        check(abs(norm(x * step) - target) < 1.e-12, 'Movement')
        out[key] = dict(step=float(step), norm=radii[key], alignment=raw * float(step))
    return out, target


def quantized(x, ref, direction, step):
    check(len(direction) == 9 and max(abs(direction)) <= 1. and abs(step) <= .5, 'Space')
    out = x.copy()
    for start in range(0, x.nnz, 250000):
        sl = slice(start, start + 250000)
        total = np.zeros_like(x.data[sl], dtype=float)
        for k, w in shares(*ref, x.indices[sl], x.data[sl], 'both'):
            total += w * direction[k]
        out.data[sl] = (x.data[sl].astype(float) * (1. + step * total)).astype('e')
    check(np.isfinite(out.data).all() and out.data.min() > 0., 'Support')
    return out
