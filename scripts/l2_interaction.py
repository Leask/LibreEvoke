"""FIT-only contextual versus lifted token scoring. No online scoring path."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from l2_budget import normalized
from l2_metrics import delta, evaluate


def rotate(counts):
    if len(counts) < 2 or min(counts) < 1:
        raise ValueError('Need other questions')
    order = np.argsort(counts, kind='stable')
    result = np.empty_like(order)
    result[order] = np.roll(order, -1)
    return result


def compare(q, d, lengths):
    if q.shape[1] != d.shape[1] or sum(lengths) != d.shape[0] or min(lengths) < 1:
        raise ValueError('Document token layout')
    sim = q @ d.T
    if sparse.issparse(sim):
        sim = sim.toarray()
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    maximum = np.maximum.reduceat(sim, starts, axis=1).mean(0, dtype=float)
    avg = np.add.reduceat(sim, starts, axis=1, dtype=float).mean(0) / lengths
    return maximum, avg


def scores(q, d, qlen, dlen, sizes):
    if len(qlen) != len(sizes) or sum(sizes) != len(dlen) or sum(qlen) != q.shape[0]:
        raise ValueError('Misaligned token block')
    other = rotate(qlen)
    qoff, doff = np.r_[0, np.cumsum(qlen)], np.r_[0, np.cumsum(dlen)]
    if doff[-1] != d.shape[0] or not np.all(sizes > 0):
        raise ValueError('Misaligned documents')
    triplets = []
    a = 0
    for i, n in enumerate(sizes):
        end = a + n
        doc = d[doff[a]:doff[end]]
        real, mean = compare(q[qoff[i]:qoff[i + 1]], doc, dlen[a:end])
        k = other[i]
        control, _ = compare(q[qoff[k]:qoff[k + 1]], doc, dlen[a:end])
        triplets.append((real, mean, control))
        a = end
    return dict(zip(('max', 'mean', 'other'), np.concatenate(triplets, axis=1), strict=True))


def fit(matrix, grade, sizes):
    scale = np.asarray([np.linalg.norm(normalized(x, sizes)) for x in matrix.T])
    if (matrix.shape != (len(grade), 2) or (scale <= 0).any()
            or not np.isfinite(scale).all()):
        raise ValueError('Collapsed control')
    diffs, weights = [], []
    for b, n in zip(sizes.cumsum(), sizes, strict=True):
        a = b - n
        y = grade[a:b]
        i, j = np.nonzero(y[:, None] > y)
        if len(i):
            diffs.append((matrix[a + i] - matrix[a + j]) / scale)
            weights.append(np.full(len(i), 1. / len(i)))
    if not diffs:
        raise ValueError('No preferences')
    x = np.vstack(diffs)
    w = np.concatenate(weights) / len(weights)

    def loss(beta):
        v = -x @ beta
        return (w @ np.logaddexp(0., v) + .0005 * (beta @ beta),
                .001 * beta - x.T @ (w * expit(v)))

    opt = minimize(loss, np.ones(2), jac=True, method='L-BFGS-B', bounds=[(0., None)] * 2,
                   options={'ftol': 1.e-14, 'gtol': 1.e-9})
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError(str(opt.message))
    return opt.x / scale


def judge(vectors, y, sizes, split=256):
    names = {stage + '_' + method for stage in ('H', 'A') for method in ('max', 'mean', 'other')}
    if set(vectors) != names | {'base'} or not 0 < split < len(sizes):
        raise ValueError('Incomplete panel')
    stop = int(sizes[:split].sum())
    coefs, views = {}, dict(vectors)
    for k in sorted(names):
        x = np.column_stack([vectors['base'], vectors[k]])
        w = fit(x[:stop], y[:stop], sizes[:split])
        views[k + '_mix'] = x @ w
        coefs[k] = w.tolist()
    rows = {k: evaluate(v[stop:], y[stop:], sizes[split:]) for k, v in views.items()}
    strict = np.isfinite(rows['base'][:, 1])
    stats = {k: dict(ndcg=float(x[:, 0].mean()), strict=float(x[strict, 1].mean()))
             for k, x in rows.items()}
    gaps = {}
    for k in ('base', 'H_mean_mix', 'H_other_mix', 'A_max_mix'):
        current = rows['H_max_mix']
        gaps[k] = dict(ndcg=delta(current[:, 0], rows[k][:, 0]),
                       strict=delta(current[strict, 1], rows[k][strict, 1]))
    checks = dict(gain=gaps['base']['ndcg']['mean'] >= .003,
                  lower=gaps['base']['ndcg']['ci'][0] > 0,
                  strict=gaps['base']['strict']['mean'] > 0,
                  controls=min(gaps[k]['ndcg']['mean'] for k in ('H_mean_mix', 'H_other_mix')) >= .001)
    return dict(stats=stats, gaps=gaps, checks=checks, eligible=all(checks.values()),
                rows=len(strict), strict_rows=int(strict.sum()), coefs=coefs)
