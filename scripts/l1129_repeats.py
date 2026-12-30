"""Contrast positive activation shares on original query support."""

from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import check, digest
from l15_slates import DATA, receipt
from l1124_softcells import shares

SEED = 1129
SOURCE = 'deda030f587a56d224d80d9dcc22ed37e151a1b3201a73d9176e9f95e579c002'


def decode(stats):
    check(np.isfinite(stats).all() and np.all((stats[:, 2] >= 0.) & (stats[:, 2] < 20.)), 'Depth')
    depth = np.rint(np.expm1(stats[:, 2].astype(float))).astype(int)
    check(depth.min() > 0 and np.max(abs(np.log1p(depth) - stats[:, 2])) < 1.e-6, 'Counts')
    h = 1. - stats[:, 0].astype(float)
    check(np.all((h >= 0.) & (h <= 1. - 1. / depth + 1.e-7)), 'Peak bound')
    return depth, h


def original(q, keys):
    keys = keys.copy()
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    check(len(ids) == 2164 and np.all(np.diff(q.indptr) == 64), 'Q64')
    with chdir('../origins-v1103'):
        path = DATA / 'fit-query.npz'
        check(digest(Path('results/fit.json')) == SOURCE, 'Source')
        check(digest(path) == receipt('fit')['features']['query']['sha'], 'Origins')
        with np.load(path, allow_pickle=False) as z:
            check(np.array_equal(z['ids'], ids), 'Query order')
            check(np.array_equal(z['slots'][:, :64].ravel(), q.indices), 'Atoms')
            check(np.array_equal(z['weight'][:, :64].ravel(), q.data), 'Mass')
            origin = z['origin'][:, :64]
            check(origin.min() >= 0 and np.all(z['owners'][origin] == np.arange(len(ids))[:, None]), 'Owners')
            depth, h = decode(z['stats'][:, :64].reshape(-1, 5))
    check(int((depth > 1).sum()) == 69824, 'Depth census')
    return q, keys, ids, depth, h


def rotate(groups, order):
    ix = np.lexsort((order, groups))
    a = groups[ix]
    starts = np.r_[0, np.flatnonzero(np.diff(a)) + 1]
    ends = np.r_[starts[1:], len(ix)] - 1
    out = np.empty_like(ix)
    out[ix] = np.roll(ix, -1)
    out[ix[ends]] = ix[starts]
    check(np.array_equal(groups[out], groups), 'Crossing')
    return out


def basis(q, ref, ids, depth, h):
    check(len(ids) == q.shape[0] and np.all(np.diff(q.indptr) == 64), 'Support')
    a = np.zeros((q.nnz, 9))
    row = np.arange(q.nnz)
    for cell, value in shares(*ref, q.indices, q.data, 'both'):
        a[row, cell] += value
    check(np.max(abs(a.sum(1) - 1.)) < 1.e-12 and a.min() >= 0., 'Shares')
    hard, = shares(*ref, q.indices, q.data, 'hard')
    group = (row // 64) * 9 + hard[0]
    order = np.concatenate([np.random.default_rng([SEED, int(i)]).random(64) for i in ids])
    loose = rotate(group, order)
    exact = rotate(group * (depth.max() + 1) + depth, order)
    return a, dict(peak=h, count=1. - 1. / depth, shuffle=h[loose], exact=h[exact])


def center(mass, a, h):
    check(np.all(mass > 0.) and np.all((h >= 0.) & (h <= 1.)), 'Bounds')
    w = mass.astype(float)[:, None] * a

    def total(x):
        return x.reshape(-1, 64, 9).sum(1)

    weight = total(w)
    avg = np.divide(total(w * h[:, None]), weight, out=np.zeros_like(weight), where=weight > 0.)
    diff = h[:, None] - np.repeat(avg, 64, axis=0)
    z = a * diff
    check(np.max(abs(total(w * diff))) < 1.e-10, 'Mass drift')
    check(np.max(abs(z).sum(1)) <= 1. + 1.e-12, 'Scale')
    return z, total(w * diff ** 2).sum(1)


def measure(mass, a, depth, values):
    m = mass.astype(float)
    repeat = m * (depth > 1)
    check(repeat.sum() > 0., 'No repeats')
    info = {}
    for name, value in values.items():
        z, var = center(m, a, value)
        norm = (m * np.square(z).sum(1)).reshape(-1, 64).sum(1)
        info[name] = dict(energy=float(norm.sum() / m.sum()), active=int((norm > 1.e-14).sum()),
                          variance=float(var.sum() / m.sum()),
                          changed=float(repeat @ (value != values['peak']) / repeat.sum()))
    return dict(n=len(m) // 64, repeated=int((depth > 1).sum()), mass=float(m.sum()),
                multi=float(repeat.sum()), info=info)
