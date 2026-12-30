"""Compile sibling evidence into one impact per original posting."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from l1_encode import check
from l2_answer_prior import RIDGE, TEMP

SEED = 26501
HEADS = ('Sibling', 'DF', 'Mix', 'Sham')


def permuted(v, group, seed):
    """Uniformly shuffle inside each group, including sparse singleton keys."""
    order = np.argsort(group, kind='stable')
    draws = np.random.default_rng(seed).permutation(len(group))
    shuffled = draws[np.argsort(group[draws], kind='stable')]
    result = np.empty_like(v)
    result[order] = v[shuffled]
    return result


def sibling(d, page, seed):
    check(d.format == 'csr' and d.has_canonical_format and (d.data > 0.).all(), 'Sparse input')
    check(len(page) == d.shape[0] and page.min() == 0 and page.max() < len(page), 'Pages')
    count = np.bincount(page)
    doc = np.repeat(page, np.diff(d.indptr))
    size = count[doc]
    group = doc.astype(np.int64) * d.shape[1] + d.indices
    order = np.argsort(group, kind='stable')
    start = np.r_[0, 1 + np.flatnonzero(np.diff(group[order]))]
    total = np.add.reduceat(d.data[order].astype(float), start)
    other = np.empty(d.nnz)
    other[order] = np.repeat(total, np.diff(np.r_[start, d.nnz]))
    del group, order, start, total, doc
    x = d.data.astype(float)
    other = (other - x) / np.maximum(1, size - 1)
    r = np.where(size == 1, 0., (x - other) / (x + other)).astype('f4')
    check(np.isfinite(r).all() and (abs(r) <= 1.).all(), 'Contrast')
    tiers = np.where(size == 1, 0, np.where(size <= 4, 1, 2))
    sham = permuted(r, d.indices.astype(np.int64) * 3 + tiers, seed)
    df = np.bincount(d.indices, minlength=d.shape[1]) / d.shape[0]
    band = np.searchsorted([.01, .10], df, side='right').astype('u1')
    return band, r, sham


def feature_rows(q, d, owner, take, structure):
    """Six components per judged pair without expanding the full corpus."""
    band, r, sham = structure
    selected = d[take]
    score = q[owner].astype(float).multiply(selected).tocsr()
    score.sort_indices()
    rows = np.repeat(np.arange(len(take)), np.diff(score.indptr))
    sought = rows * np.int64(d.shape[1]) + score.indices
    have = np.repeat(np.arange(len(take)), np.diff(selected.indptr)) * np.int64(d.shape[1]) + selected.indices
    loc = np.searchsorted(have, sought)
    check(np.array_equal(have[loc], sought), 'Join')
    original = loc - selected.indptr[rows] + d.indptr[take[rows]]
    check(np.array_equal(d.indices[original], score.indices), 'Posting identity')
    columns = 6 * rows + 2 * band[score.indices]

    def components(v):
        y = np.zeros(len(take) * 6)
        np.add.at(y, columns, .5 * (1. + v[original].astype(float)) * score.data)
        np.add.at(y, columns + 1, .5 * (1. - v[original].astype(float)) * score.data)
        result = y.reshape(len(take), 6)
        np.testing.assert_allclose(result.sum(1), score.sum(1).A1, rtol=1.e-12, atol=1.e-15)
        return result

    return components(r), components(sham)


def training_rows(x, labels, owner):
    blocks, mass = [], []
    for idx in np.split(np.arange(len(owner)), 1 + np.flatnonzero(np.diff(owner))):
        pos, neg = idx[labels[idx] == 1], idx[labels[idx] == 0]
        if len(pos) and len(neg):
            block = (x[neg, None, :] - x[pos][None, :, :]).reshape(-1, x.shape[1])
            blocks.append(block)
            mass.append(np.full(len(block), 1. / len(block)))
    check(bool(blocks), 'No pairs')
    return np.vstack(blocks), np.concatenate(mass) / len(blocks)


def objective(w, values, mass, width):
    x = np.repeat(w, width)
    z = values @ x
    loss = mass @ np.logaddexp(0., z) + .5 * RIDGE * np.sum((x - 1.) ** 2)
    grad = values.T @ (mass * expit(z)) + RIDGE * (x - 1.)
    return float(loss), grad.reshape(len(w), width).sum(1)


def fit(x, labels, owner, rms, head):
    width = {'Mix': 6, 'DF': 2, 'Sham': 1, 'Sibling': 1}[head]
    check(x.shape == (len(labels), 12) and np.isfinite(x).all() and rms > 0., 'Design')
    check((np.diff(owner) >= 0).all() and np.isin(labels, [0, 1]).all(), 'Labels')
    v, mass = training_rows(x / (TEMP * rms), labels, owner)
    init = np.ones(12 // width)
    args = v, mass, width
    result = minimize(objective, init, args=args, method='L-BFGS-B', jac=True,
                      bounds=[(.5, 1.5)] * len(init), options=dict(maxiter=256, ftol=1.e-14, gtol=1.e-9))
    grad = float(abs(result.x - np.clip(result.x - result.jac, .5, 1.5)).max())
    initial = objective(init, *args)[0]
    check(grad <= 1.e-5 and result.fun <= initial + 1.e-12, 'Optimization')
    return np.repeat(result.x, width), dict(gradient=grad, initial=initial, loss=float(result.fun),
                                           pairs=len(v), steps=int(result.nit))


def compile_index(d, structure, w, sham=False):
    band, r, control = structure
    x = control if sham else r
    check(w.shape == (6,) and np.isfinite(w).all() and w.min() >= .5 and w.max() <= 1.5, 'Scale')
    y = d.copy()
    floor = float(np.nextafter(np.float16(0.), np.float16(1.)))
    underflow = 0
    for i in range(0, d.nnz, 1048576):
        sl = slice(i, i + 1048576)
        a = (1. + x[sl].astype(float)) * .5
        k = 2 * band[d.indices[sl]]
        factor = a * w[k] + (1. - a) * w[k + 1]
        raw = (d.data[sl] * factor).astype('f2')
        underflow += int((raw == 0.).sum())
        y.data[sl] = np.maximum(floor, raw)
    check(np.isfinite(y.data).all() and (y.data > 0.).all(), 'Compiled impact')
    return y, underflow
