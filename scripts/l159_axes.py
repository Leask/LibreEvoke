"""Descriptive, symmetric replacement of crossed margin coordinates."""

import numpy as np

from l1_encode import check
from l111_eval import interval
from l135_run import polarity
from l157_project import PAIRS


def spread(scores, labels, buckets):
    shape = (len(buckets), len(PAIRS))
    out = np.ones(shape) * np.nan
    for k, (a, b) in enumerate(PAIRS):
        fit = np.isfinite(labels) & (buckets != a) & (buckets != b)
        if fit.sum() < 3:
            continue
        value = scores[fit] if scores.ndim == 1 else scores[fit, k]
        sd = np.std(value)
        if sd > 1.e-10:
            out[:, k] = sd
    return out


def mixed(signal, common):
    c = signal[:, 0] + signal[:, 1]
    b = common[:, 0] - common[:, 1]
    return np.column_stack([c > abs(b), np.sign(c) * (abs(c) > abs(b))])


def split(left, right):
    base = polarity(left)[:, [0, 2]]
    end = polarity(right)[:, [0, 2]]
    contrast = mixed(right, left)
    common = mixed(left, right)
    a = .5 * ((contrast - base) + (end - common))
    b = .5 * ((common - base) + (end - contrast))
    check(np.array_equal(a + b, end - base), 'Non-additive result')
    return dict(contrast=a, common=b, total=end - base)


def describe(values, group, link):
    ids, ix, count = np.unique(group, return_inverse=True, return_counts=True)
    _, j, size = np.unique(link[ids], return_inverse=True, return_counts=True)
    v = np.bincount(ix, values) / count
    u = np.bincount(j, v) / size
    return dict(pooled=float(values.sum()), component=interval(v), linked=interval(u),
                outside=float(v[j != size.argmax()].mean()) if len(size) > 1 else None)


def analyze(m, scale, group, link):
    results = {}
    for unit in ('panel', 'support'):
        data = {}
        for name, v in m.items():
            rms = np.sqrt(np.square(v).mean())
            sd = scale[name]
            denom = rms if unit == 'panel' else np.where(np.isfinite(sd), sd, rms)
            check(rms > 0. and np.all(denom > 0.), 'No scale')
            data[name] = v / denom
            check(np.array_equal(polarity(data[name]), polarity(v)), 'Endpoint changed')
        table = results[unit] = {}
        for a, b in [('lexical', 'learned'), ('learned', 'teacher'),
                     ('learned', 'inside'), ('lexical', 'teacher')]:
            change = split(data[a], data[b])
            table[a + '_' + b] = {
                k: {label: describe(col, group, link) for label, col in zip(('win', 'net'), w.T, strict=True)}
                for k, w in change.items()
            }
    return results
