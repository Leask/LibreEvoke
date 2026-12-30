"""Human multi-objective residuals on frozen document soft cells."""

from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.special import expit
import torch

from l1_encode import check
from l1124_softcells import shares

STEPS = 32
LENGTH = .5
TRAIN = ('cone', 'mean', 'shuffle')
ARMS = ('lexical', 'hard', 'soft', *TRAIN, 'reverse')


def linear_map(d, pos, owner, ref, coef, hit, keys):
    """Return the score Jacobian with respect to per-token responses."""
    n = len(keys)
    token = np.zeros((len(owner), 9))
    for start in range(0, d.shape[0], 2048):
        stop = min(start + 2048, d.shape[0])
        sl = slice(d.indptr[start], d.indptr[stop])
        keep = pos[sl] >= 0
        vals = d.data[sl][keep].astype(float)
        atoms = d.indices[sl][keep]
        for cell, part in shares(*ref, atoms, vals, 'both'):
            np.add.at(token, (pos[sl][keep], cell), vals * part)
    t, k = np.nonzero(token)
    group = 9 * owner[t] + k
    size = 9 * d.shape[0]
    den = np.bincount(group, token[t, k], minlength=size)
    avg = sparse.csr_matrix((token[t, k] / den[group], (group, t)), shape=(size, len(owner)))
    del token, group, t, k
    row, atom, q, val = hit
    index = d.copy()
    index.data = np.arange(1, d.nnz + 1, dtype='i')
    at = np.asarray(index[keys[row, 1], atom]).ravel() - 1
    check((at >= 0).all() and np.array_equal(d.data[at], val), 'Hit alignment')
    dest = pos[at]
    valid = dest >= 0
    check(np.array_equal(owner[dest[valid]], keys[row[valid], 1]), 'Owner drift')
    mass = q.astype(float) * val
    radius = .5 * np.minimum(coef - .5, 1.5 - coef)
    total = np.zeros(len(row))
    grid = np.zeros(len(row))
    center = np.zeros(9 * n)
    for cell, part in shares(*ref, atom, val, 'both'):
        w = mass * part
        grid += w * coef[cell]
        beta = w * radius[cell] * valid
        total += beta
        center += np.bincount(9 * row + cell, beta, minlength=9 * n)
    direct = sparse.csr_matrix((total[valid], (row[valid], dest[valid])), shape=(n, len(owner)))
    i, k = np.nonzero(center.reshape(n, 9))
    request = sparse.csr_matrix((center[9 * i + k], (i, 9 * keys[i, 1] + k)), shape=(n, size))
    m = direct - request @ avg
    m.eliminate_zeros()
    check(np.max(abs(m @ np.ones(len(owner)))) < 1.e-10, 'Constant response')
    return m, np.bincount(row, grid, minlength=n)


def tasks(db, paired, mask):
    items = []
    for rows in (db['ordinary'], db['dual'], paired['agree'][0]):
        edges = rows[mask[rows[:, 0]]]
        check(len(edges) > 0 and mask[edges].all(), 'Crossing')
        ids = db['group'][edges[:, 0]]
        g, ix, size = np.unique(ids, return_inverse=True, return_counts=True)
        links, cluster, extent = np.unique(db['links'][g], return_inverse=True, return_counts=True)
        grouped = 1. / (len(links) * extent[cluster[ix]] * size[ix])
        wt = np.column_stack([np.full(len(ids), 1. / len(ids)), grouped])
        check(np.allclose(wt.sum(0), 1.), 'Task mass')
        items.append((edges[:, ::2], edges[:, 1::2], wt))
    return items


def risk(scores, tasks, scale, gradient=True):
    """Columns are ordinary, dual, agreement; each has count then link risk."""
    value = []
    grad = np.zeros((len(scores), 2 * len(tasks))) if gradient else None
    for k, (i, j, weights) in enumerate(tasks):
        z = (scores[i] - scores[j]) / scale
        worst = z[:, 0] if z.shape[1] == 1 else z.min(1)
        value.extend(np.logaddexp(0., -worst) @ weights)
        if gradient:
            active = z == worst[:, None]
            factor = -expit(-worst) / (scale * active.sum(1))
            for l in range(2):
                w = (weights[:, l] * factor)[:, None] * active
                pos = np.bincount(i.ravel(), w.ravel(), minlength=len(scores))
                neg = np.bincount(j.ravel(), w.ravel(), minlength=len(scores))
                grad[:, 2 * k + l] = pos - neg
    return np.array(value), grad


def direction(grad, mean=False):
    norm = np.linalg.norm(grad, axis=1)
    check(np.isfinite(norm).all() and norm.min() > 0., 'Missing gradient')
    g = grad / norm[:, None]
    p = g.mean(0)
    if not mean:
        gram = g @ g.T
        for r in range(1, len(g) + 1):
            for ix in combinations(range(len(g)), r):
                block = np.ones((r + 1, r + 1))
                block[:r, :r] = gram[np.ix_(ix, ix)]
                block[-1, -1] = 0.
                goal = np.zeros(r + 1)
                goal[-1] = 1.
                sol = np.linalg.lstsq(block, goal, rcond=1.e-12)[0][:r]
                if sol.min() >= -1.e-10 and abs(sol.sum() - 1.) < 1.e-9:
                    x = sol @ g[list(ix)]
                    if x @ x < p @ p:
                        p = x
        check((g @ p).min() >= p @ p - 1.e-8, 'Hull optimality')
    length = np.linalg.norm(p)
    step = -p / length if length >= 1.e-9 else np.zeros_like(p)
    return step, float((-g @ step).min())


def encode_response(h, base, v, order=None):
    arg = torch.as_tensor(v, dtype=h.dtype, device=h.device)
    u = torch.tanh(h @ arg).cpu().numpy().astype(float)
    if order is not None:
        u = u[order]
    return base + (1. - np.abs(base)) * u


def train(h, base, m, scores, terms, scale, mean, steps=STEPS):
    v = np.zeros(h.shape[1])
    alignment, losses = [], []
    residual = 1. - np.abs(base)
    for iteration in range(steps + 1):
        u = torch.tanh(h @ torch.as_tensor(v, dtype=h.dtype, device=h.device)).cpu().numpy()
        pred = scores + m @ (residual * u)
        loss, dv = risk(pred, terms, scale, iteration < steps)
        losses.append(loss.tolist())
        if iteration == steps:
            break
        delta = (m.T @ dv) * (residual * (1. - u.astype(float) ** 2))[:, None]
        tx = torch.as_tensor(delta, device=h.device, dtype=h.dtype)
        grad = (tx.T @ h).cpu().numpy().astype(float)
        step, worst = direction(grad, mean)
        v += (LENGTH / steps) * step
        alignment.append(worst)
    check(np.isfinite(losses).all() and np.linalg.norm(v) <= LENGTH + 1.e-10, 'Trace')
    return v, dict(coef=v.tolist(), norm=float(np.linalg.norm(v)), alignment=alignment, loss=losses)


def screen(tables):
    result = {}
    pair = tables['dual']['arms']
    for arm in ('lexical', 'hard', 'soft', 'mean', 'shuffle', 'reverse'):
        result[arm] = bool((np.array(pair['cone']) > np.array(pair[arm]) + 1.e-12).all())
    for task in ('agree', 'ordinary'):
        a = tables[task]['arms']
        result[task] = all(np.all(np.array(a['cone'][0]) + 1.e-12 >= a[k][0])
                           for k in ('lexical', 'soft'))
    return result
