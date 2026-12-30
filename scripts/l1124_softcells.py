"""Soft membership only during document construction and supervision."""

import numpy as np

from l1_encode import check
from l156_response import bucket

MODES = ('hard', 'df', 'strength', 'both')
ARMS = ('lexical',) + tuple(a + suffix for a in MODES for suffix in ('', '_grid'))


def ramp(x, start, end):
    check(start > 0 and end > start and (x >= 0.).all(), 'Axis')
    u = .5 + np.log(np.maximum(x, start * .01) / start) / np.log(end / start)
    u = np.clip(u, 0., 2.)
    i = np.minimum(u.astype(int), 1)
    return i, u - i


def shares(freq, mean, col, val, mode):
    check(mode in MODES, 'Unknown map')
    v = val.astype(float)
    if mode in ('df', 'both'):
        i, a = ramp(freq[col], .02, .2)
        df = ((i, 1. - a), (i + 1, a))
    else:
        df = ((np.searchsorted([.02, .2], freq[col], side='right'), 1.),)
    if mode in ('strength', 'both'):
        j, b = ramp(v / mean[col], 2. / 3., 1.5)
        strength = ((j, 1. - b), (j + 1, b))
    else:
        strength = ((bucket(val, mean[col]), 1.),)
    for x, left in df:
        for y, right in strength:
            yield 3 * x + y, left * right


def design(hit, n, ref, mode):
    row, atom, q, w = hit
    z = np.zeros(n * 9)
    for cell, share in shares(*ref, atom, w, mode):
        z += np.bincount(row * 9 + cell, q.astype(float) * w * share, minlength=n * 9)
    return z.reshape(n, 9)


def encode(d, ref, c, pos, response, mode):
    check(c.shape == (9,) and min(c) >= .5 and max(c) <= 1.5, 'Range')
    check(len(pos) == d.nnz and pos.min() >= -1 and pos.max() < len(response), 'Peak')
    check(np.isfinite(response).all() and max(abs(response)) <= 1., 'Response')
    plain = d.copy()
    out = d.copy()
    error = 0.
    for i in range(0, d.shape[0], 512):
        j = min(i + 512, d.shape[0])
        sl = slice(d.indptr[i], d.indptr[j])
        row = np.repeat(np.arange(j - i), np.diff(d.indptr[i:j + 1]))
        val = d.data[sl]
        mass = val.astype(float)
        t = response[pos[sl]].astype(float)
        grid = np.zeros_like(mass)
        value = np.zeros_like(mass)
        parts = list(shares(*ref, d.indices[sl], val, mode))
        den = np.zeros(9 * (j - i))
        num = np.zeros_like(den)
        balance = np.zeros_like(den)
        # Neighboring brackets can contribute to the same cell.
        for cell, share in parts:
            group = row * 9 + cell
            coef = c[cell]
            space = np.minimum(coef - .5, 1.5 - coef) * (pos[sl] >= 0)
            w = mass * share * space
            den += np.bincount(group, w, minlength=len(den))
            num += np.bincount(group, w * t, minlength=len(den))
        mid = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        for cell, share in parts:
            group = row * 9 + cell
            coef = c[cell]
            space = np.minimum(coef - .5, 1.5 - coef) * (pos[sl] >= 0)
            delta = .5 * space * (t - mid[group])
            balance += np.bincount(group, mass * share * delta, minlength=len(den))
            grid += share * coef
            value += share * (coef + delta)
        error = max(error, float(np.abs(balance).max()))
        check(error < 1.e-10, 'Fractional mass')
        for scale, dest in [(grid, plain), (value, out)]:
            check(scale.min() >= .5 - 1.e-12 and scale.max() <= 1.5 + 1.e-12, 'Overflow')
            y = (mass * scale).astype('e')
            check(np.isfinite(y).all() and y.min() > 0., 'Lost support')
            dest.data[sl] = y
    return plain, out, error


def screen(tables, outside, name, controls):
    def leads(block, other):
        w = block['dual']['arms']
        return bool((np.array(w[name]) > np.array(w[other]) + 1.e-12).all())

    def retain(block, task):
        w = block[task]['arms']
        return bool((np.array(w[name][0]) + 1.e-12 >= np.array(w['lexical'][0])).all())

    gates = {}
    for scope, block in [('all', tables), ('outside', outside)]:
        part = {k: leads(block, k) for k in controls}
        for task in ('agree', 'ordinary'):
            part[task] = retain(block, task)
        gates[scope] = part
    gates['passed'] = all(all(col.values()) for col in gates.values())
    return gates
