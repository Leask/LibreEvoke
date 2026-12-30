"""Paired checkpoint diagnosis, not a deployable scoring rule."""

from math import fsum

import numpy as np

from l1_encode import check

FIELDS = ('w', 'p', 'cw', 'cp', 'bw', 'bp', 'dc', 'db', 'loss')


def margins(score, rows):
    v = score[rows[:, ::2]] - score[rows[:, 1::2]]
    check(v.shape == (len(rows), 2) and np.isfinite(v).all(), 'Margins')
    return v.astype(float)


def metric(pair):
    good = (pair > 0).all(axis=1)
    return np.c_[good, good.astype(int) - (pair < 0).all(axis=1)].astype(float)


def cross(direction, bias):
    a, b = direction.astype(np.longdouble).T
    x, y = bias.astype(np.longdouble).T
    reconstructed = np.c_[(a + b) + (x - y), (a + b) - (x - y)]
    exact = np.array([[fsum([u, v, i, -j]), fsum([u, v, -i, j])]
                      for (u, v), (i, j) in zip(direction, bias, strict=True)])
    check(np.array_equal(np.sign(reconstructed), np.sign(exact)), 'Cross sign')
    return metric(exact)


def surrogate(x, temperature):
    return np.logaddexp(0., np.logaddexp.reduce(-x / temperature[:, None], 1))


def changes(old, new, lexical, temperature, robust):
    check((temperature > 0.).all() and old.shape == new.shape == lexical.shape, 'Inputs')
    base = metric(old)
    check(np.array_equal(cross(old, old), base), 'Baseline signs')
    check(np.array_equal(cross(new, new), metric(new)), 'Final signs')
    delta_c = (new - old).mean(1)
    delta_b = (abs(new[:, 0] - new[:, 1]) - abs(old[:, 0] - old[:, 1])) * .5
    check(np.allclose(delta_c - delta_b, new.min(1) - old.min(1)), 'Minimum')
    remove = lexical.clip(min=0.) if robust else 0.
    loss = surrogate(new - remove, temperature) - surrogate(old - remove, temperature)
    return np.c_[metric(new) - base, cross(new, old) - base, cross(old, new) - base,
                 delta_c / temperature, delta_b / temperature, loss]


def collapse(rows, values):
    unique, index = np.unique(rows, axis=0, return_inverse=True)
    total = np.zeros((len(unique), values.shape[1]))
    np.add.at(total, index, values)
    return unique, total / np.bincount(index)[:, None]


def grouped(x, group, links):
    check(len(x) > 0 and np.isfinite(x).all(), 'No finite rows')
    ids, rows = collapse(group, x)
    lid, link = collapse(links[ids], rows)
    return dict(n=len(x), groups=len(ids), links=len(lid), row=x.mean(0).tolist(),
                component=rows.mean(0).tolist(), link=link.mean(0).tolist())


def gate(tables, name):
    def better(scope, start):
        return all(min(view[scope][name][k][start:start + 2]) > 1.e-12
                   for view in tables.values() for k in ('row', 'link'))

    full = {k: better(k, 0) for k in ('train', 'matched', 'held')}
    direction = {k: better(k, 2) for k in full}
    return dict(actual=full, contrast=direction, cancellation=all(direction.values()) and not full['held'])
