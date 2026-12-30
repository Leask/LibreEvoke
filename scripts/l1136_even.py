"""Exact removal of supplementary orientation without removing the pair."""

import numpy as np

from l1_encode import check
from l1135_inject import ARMS as PRIOR_ARMS

ARMS = PRIOR_ARMS + ('even_a', 'even_b', 'reverse_a', 'reverse_b')


def controls(name, edges, k):
    yield name, edges, k
    if name.startswith('source_'):
        check(len(edges) % k == 0 and edges.shape[1] == 2, 'Pair order')
        mirrored = np.stack([edges, edges[:, ::-1]], axis=1).reshape(-1, 2)
        yield 'even_' + name[-1], mirrored, 2 * k
        yield 'reverse_' + name[-1], edges[:, ::-1], k


def identity(m):
    a = np.logaddexp(0., -m)
    b = np.logaddexp(0., m)
    even = np.logaddexp(m / 2., -m / 2.)
    error = max(np.max(abs(a - even + m / 2.)), np.max(abs(b - even - m / 2.)))
    check(error < 1.e-11, 'Parity decomposition')
    return float(error)


def joint(rows, left, right):
    i, j = rows[:, ::2], rows[:, 1::2]
    for score in (left, right):
        check(np.isfinite(score[rows]).all(), 'Missing score')
    a = np.all(left[i] > left[j], axis=1)
    b = np.all(right[i] > right[j], axis=1)
    cells = np.bincount(a.astype(int) * 2 + b, minlength=4)
    check(cells.sum() == len(rows) and cells[2] - cells[1] == a.sum() - b.sum(), 'Counts')
    return cells.tolist()


def compare(db, paired, scores, keep):
    out = {}
    for task, ix in [('dual', db['dual']), ('agree', paired['agree'][0]), ('ordinary', db['ordinary'])]:
        rows = ix[keep[ix[:, 0]]]
        check(keep[rows].all(), 'Mixed panels')
        out[task] = {key: joint(rows, scores['source_' + key], scores['even_' + key]) for key in 'ab'}
    return out
