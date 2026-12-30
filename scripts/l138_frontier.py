"""Fit a document with fixed, query-specific background competition."""

import numpy as np
from scipy.special import expit

from l1_encode import check
from l136_imprint import budget, dense_row, move

ARMS = ('learned', 'broad', 'shuffled', 'opposite', 'random')


def calibration(scores, broad=False):
    n = scores.shape[1]
    check(n >= 20 and np.isfinite(scores).all(), 'Bad calibration pool')
    i, j = (n // 2, 3 * n // 4) if broad else (10, 20)
    x = np.partition(scores, (n - i, n - j), axis=1)
    b, left = x[:, n - i], x[:, n - j]
    width = np.maximum(b - left, .01 * scores.std(axis=1))
    return b[:, None], np.maximum(1.e-8, width[:, None])


def probability(x, profile):
    b, a = profile
    return expit((x - b) / a)


def fit_doc(q, d, source, teacher, profiles, perm, rng):
    check(source.shape == teacher.shape == (q.shape[0], d.shape[0]), 'Alignment')
    w, row, col = dense_row(d)
    limit = budget(w)
    ties = rng.random(w.shape)

    def project(y):
        g = np.zeros_like(w)
        g[row, col] = (q.T @ y)[d.indices, row]
        return g

    def response(key):
        s, t = profiles[key]
        return probability(source, s), probability(teacher, t)

    s, t = response('learned')
    a, b = response('broad')
    g = project(t - s)
    priorities = dict(learned=g, broad=project(b - a), shuffled=project(t[perm] - s),
                      opposite=-g, random=rng.normal(size=w.shape))
    return {k: move(w, v, ties, limit)[row, col] for k, v in priorities.items()}
