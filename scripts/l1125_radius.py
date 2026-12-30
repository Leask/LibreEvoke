"""Allocate one bounded radius per stored document posting."""

import numpy as np

from l1_encode import check
from l1124_softcells import shares

ARMS = ('lexical', 'hard_grid', 'hard', 'soft', 'basis', 'refit',
        'combined', 'capped', 'shuffle')


def radius(x):
    return np.minimum(x - .5, 1.5 - x).clip(min=0.)


def centered(row, mass, parts, space, signal):
    size = 9 * (int(row[-1]) + 1)
    den = np.zeros(size)
    top = np.zeros(size)
    for (k, a), r in zip(parts, space, strict=True):
        index = 9 * row + k
        weight = mass * a * r
        den += np.bincount(index, weight, minlength=size)
        top += np.bincount(index, weight * signal, minlength=size)
    mean = np.divide(top, den, out=np.zeros(size), where=den > 0)
    delta = np.zeros_like(mass)
    err = np.zeros(size)
    for (k, a), r in zip(parts, space, strict=True):
        index = 9 * row + k
        step = .5 * a * (r * (signal - mean[index]))
        delta += step
        err += np.bincount(index, mass * step, minlength=size)
    check(abs(err).max() < 1.e-10, 'Cell balance')
    return delta


def transport(row, mass, parts, c, ok, t, shuffled):
    u = sum(a * c[k] for k, a in parts)
    split = [radius(c[k]) * ok for k, _ in parts]
    old = sum(a * r for (_, a), r in zip(parts, split, strict=True))
    total = radius(u) * ok
    check((total >= old - 1.e-12).all(), 'Concavity')
    full = [total] * len(parts)
    soft = centered(row, mass, parts, split, t)
    new = centered(row, mass, parts, full, t)
    alt = centered(row, mass, parts, full, shuffled)
    before = np.bincount(row, mass * abs(soft))
    after = np.bincount(row, mass * abs(new))
    scale = np.divide(before, after, out=np.ones_like(before), where=after > 0.)
    cap = new * np.minimum(scale, 1.)[row]
    check((np.bincount(row, mass * abs(cap)) <= before + 1.e-11).all(), 'Budget')
    diff = dict(soft=soft, combined=new, capped=cap, shuffle=alt)
    for v in diff.values():
        check((abs(v) <= total + 1.e-12).all(), 'Overflow')
        check(abs(np.bincount(row, mass * v)).max() < 1.e-10, 'Unbalanced')
    return u, diff, old, total


def replay(x, ref, c, p, response, permuted):
    names = ('soft', 'combined', 'capped', 'shuffle')
    out = {k: x.copy() for k in names}
    stats = dict(mass=0., old=0., total=0., slots=int(x.nnz), more=0)
    for k in names:
        stats[k] = 0.
    for start in range(0, x.shape[0], 512):
        stop = min(x.shape[0], start + 512)
        row = np.repeat(np.arange(stop - start), np.diff(x.indptr[start:stop + 1]))
        sl = slice(x.indptr[start], x.indptr[stop])
        mass = x.data[sl].astype(float)
        pos = p[sl]
        parts = list(shares(*ref, x.indices[sl], mass, 'both'))
        u, diff, old, total = transport(row, mass, parts, c, pos >= 0,
                                        response[pos].astype(float), permuted[pos].astype(float))
        stats['mass'] += float(mass.sum())
        stats['old'] += float(mass @ old)
        stats['total'] += float(mass @ total)
        stats['more'] += int((total > old + 1.e-12).sum())
        for k, step in diff.items():
            stats[k] += float(mass @ abs(step))
            y = (mass * (u + step)).astype('e')
            check(np.isfinite(y).all() and y.min() > 0., 'Lost posting')
            out[k].data[sl] = y
    return out, stats
