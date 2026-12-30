"""Require a shared residual step across four existing training blocks."""

import numpy as np
from scipy.optimize import minimize
import torch

from l1_encode import check
from l1147_cone import LENGTH, STEPS, direction, risk, tasks

TRAIN = ('shared', 'equal', 'permuted')
NEW = (*TRAIN, 'opposite')


def solve(grad, mean=False):
    norms = np.linalg.norm(grad, axis=1)
    check(np.isfinite(norms).all() and norms.min() > 0., 'Gradient')
    g = grad / norms[:, None]
    w = np.full(len(g), 1. / len(g))
    if not mean:
        gram = g @ g.T
        result = minimize(lambda v: .5 * v @ gram @ v, w, jac=lambda v: gram @ v,
                          method='SLSQP', bounds=[(0., 1.)] * len(w),
                          constraints=dict(type='eq', fun=lambda v: v.sum() - 1.,
                                           jac=lambda v: np.ones_like(v)),
                          options={'ftol': 1.e-14, 'maxiter': 300})
        w = result.x
        check(result.success and w.min() >= -1.e-10 and abs(w.sum() - 1.) < 1.e-9, 'Simplex')
    p = w @ g
    size = np.linalg.norm(p)
    gap = float(p @ p - (g @ p).min())
    check(mean or gap <= 1.e-6, 'Support plane')
    move = -p / size if size >= 1.e-7 else np.zeros_like(p)
    alignment = float((-g @ move).min())
    check(mean or alignment >= -1.e-6, 'Non-descent')
    return move, alignment, gap


def blocks(db, paired, take):
    out, counts = [], []
    for b in np.unique(db['block'][~take]):
        mask = db['block'] == b
        check(not np.any(take & mask), 'Target block')
        part = tasks(db, paired, mask)
        item = []
        for i, _, _ in part:
            links = db['links'][db['group'][i[:, 0]]]
            item.extend([len(i), len(np.unique(links))])
        counts.append(item)
        out.append((np.flatnonzero(mask), part))
    sizes = np.asarray(counts)
    check(len(out) == 4 and sizes.min() > 0, 'Training sources')
    return out, sizes / sizes.sum(0)


def partition(m, h, groups):
    parts = []
    seen = np.zeros(m.shape[1], bool)
    for rows, terms in groups:
        fold = m[rows]
        cols = np.unique(fold.indices)
        check(not seen[cols].any(), 'Feature reused across sources')
        seen[cols] = True
        parts.append((rows, terms, fold[:, cols].T, cols, h[cols]))
    check(seen.all(), 'Orphan feature')
    return parts


def train(h, base, m, scores, groups, weights, scale, mean, old=None, steps=STEPS):
    v = np.zeros(h.shape[1])
    alignment, gaps, losses = [], [], []
    residual = 1. - np.abs(base)
    parts = partition(m, h, groups)

    def predict(head):
        vector = torch.as_tensor(head, dtype=h.dtype, device=h.device)
        u = torch.tanh(h @ vector).cpu().numpy().astype(float)
        return scores + m @ (residual * u), u

    extra = {}
    for iteration in range(steps + 1):
        pred, u = predict(v)
        loss, gradients = [], []
        for rows, terms, jac, cols, feat in parts:
            obj, dv = risk(pred, terms, scale, iteration < steps)
            loss.extend(obj.tolist())
            if iteration < steps:
                local = residual[cols] * (1. - u[cols] ** 2)
                delta = (jac @ dv[rows]) * local[:, None]
                tx = torch.as_tensor(delta, device=h.device, dtype=h.dtype)
                gradients.append((tx.T @ feat).cpu().numpy().astype(float))
        losses.append(loss)
        if iteration == steps:
            break
        grad = np.vstack(gradients)
        if iteration == 0 and old is not None:
            pooled = (np.stack(gradients) * weights[:, :, None]).sum(0)
            initial, _ = direction(pooled)
            extra['pooled_min'] = float((-grad @ initial / np.linalg.norm(grad, axis=1)).min())
            held, _ = predict(old)
            extra['pooled_end'] = np.concatenate(
                [risk(held, t, scale, False)[0] for _, t in groups]).tolist()
        step, worst, gap = solve(grad, mean)
        alignment.append(worst)
        gaps.append(gap)
        v += (LENGTH / steps) * step
    check(np.isfinite(losses).all() and np.linalg.norm(v) <= LENGTH + 1.e-10, 'Trace')
    return v, dict(coef=v.tolist(), norm=float(np.linalg.norm(v)), alignment=alignment,
                   gap=gaps, loss=losses, **extra)


def screen(tables):
    out = {}
    pair = tables['dual']['arms']
    for key, value in pair.items():
        if key != 'shared':
            out[key] = bool((np.array(pair['shared']) > np.array(value) + 1.e-12).all())
    for task in ('ordinary', 'agree'):
        g = tables[task]['arms']
        out[task] = all(np.all(np.array(g['shared'][0]) + 1.e-12 >= g[k][0]) for k in ('lexical', 'soft'))
    return out
