"""Per-list score geometry and human-preserving dense residual emphasis."""

import numpy as np
import torch
from torch.nn import functional as F

from l2_metrics import delta, evaluate

ARMS = ('F', 'P', 'R', 'N')


def angular(z, grade, mode, weight=None):
    if mode not in ARMS or z.ndim != 1 or z.shape != grade.shape:
        raise ValueError('Invalid training arm')
    hi, lo = torch.where(grade[:, None] > grade)
    if not len(hi):
        raise ValueError('No strict pairs')
    centered = z - z.mean()
    rms = centered.square().mean().sqrt()
    if not torch.isfinite(rms).item() or rms.item() <= 1.e-6:
        raise ValueError('Degenerate scale')
    x = centered / (rms.detach() if mode == 'F' else rms)
    terms = F.softplus(x[lo] - x[hi])
    if mode in ('R', 'N'):
        if weight is None or weight.shape != terms.shape or not ((weight == 1) | (weight == 2)).all():
            raise ValueError('Bad pair weights')
        loss = terms @ weight / weight.sum()
    else:
        if weight is not None:
            raise ValueError('Unexpected weights')
        loss = terms.mean()
    return loss, rms.detach()


def emphasis(semantic, offset, dense, grade, rng):
    """Remove predictable dense components; orient and key by original pair."""
    if (grade.ndim != 1 or any(v.shape != grade.shape or not np.isfinite(v).all()
                              for v in (semantic, offset, dense))):
        raise ValueError('Misaligned list')
    x = np.column_stack((np.ones(len(dense)), semantic, offset))
    y = dense.astype(np.float64)
    coeff, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    e = y - x @ coeff
    hi, lo = np.where(grade[:, None] > grade)
    if not len(hi):
        raise ValueError('No strict pairs')
    z = semantic + offset
    support = e[hi] - e[lo] > 1.e-8
    weights = 1. + support
    strata = np.stack((grade[hi], grade[lo], np.sign(z[hi] - z[lo])), axis=1)
    shuffled = weights.copy()
    for key in np.unique(strata, axis=0):
        idx = np.flatnonzero((strata == key).all(axis=1))
        shuffled[idx] = rng.permutation(weights[idx])
    stats = dict(pairs=len(hi), doubled=int(support.sum()), changed=int((shuffled != weights).sum()),
                 energy=float(e @ e), total=float(np.sum((y - y.mean()) ** 2)), rank=int(rank),
                 ties=int((strata[:, 2] == 0).sum()), two_items=len(y) == 2)
    return weights, shuffled, stats


def probe(z, grade):
    z = z.detach().double().requires_grad_(True)
    grads, values = {}, {}
    for arm in ('F', 'P'):
        v, _ = angular(z, grade, arm)
        grads[arm], = torch.autograd.grad(v, z)
        values[arm] = v.item()
    a, b = grads['F'], grads['P']
    axis = F.normalize(z.detach() - z.detach().mean(), dim=0)
    if (values['F'] != values['P']
            or not torch.allclose(b, a - axis * (axis @ a), rtol=1.e-7, atol=1.e-9)):
        raise ValueError('Not the projected gradient')
    return dict(f2=float(a @ a), p2=float(b @ b), radial2=float((axis @ a) ** 2))


def summarize(arrays, stats, grade, lengths, changed):
    if (set(arrays) != {'zero', 'C', *ARMS} or set(stats) != set(ARMS)
            or not 0 <= changed <= 199):
        raise ValueError('Incomplete arms')
    metrics, ndcg = {}, {}
    for arm, scores in arrays.items():
        metrics[arm] = {}
        for key in ('semantic', 'mixed'):
            v, pairs = evaluate(scores[key], grade, lengths).T
            metrics[arm][key] = [float(v.mean()), float(np.nanmean(pairs))]
            if key == 'mixed':
                ndcg[arm] = v
    gaps = {a + '-' + b: delta(ndcg[a], ndcg[b])
            for a in ARMS for b in ('zero', 'C', 'P', 'F', 'N') if a != b}
    gates = {}
    for arm, controls in [('P', ('F', 'C')), ('R', ('P', 'N', 'C'))]:
        change = gaps[arm + '-zero']
        ratios = np.asarray(stats[arm]['ratios'])
        if ratios.shape != (3,) or not np.isfinite(ratios).all() or ratios.min() <= 0.:
            raise ValueError('Invalid resource measurement')
        gates[arm] = dict(
            effect=change['mean'] >= .001 and all(
                gaps[arm + '-' + b]['mean'] >= .001 for b in controls),
            lower=change['ci'][0] >= -.002,
            accuracy=metrics[arm]['mixed'][1] - metrics['zero']['mixed'][1] >= -.002,
            cost=bool(ratios.max() <= 1.02),
            support=arm == 'P' or changed >= 64)
    return dict(metrics=metrics, gaps=gaps, gates=gates,
                eligible={k: all(v.values()) for k, v in gates.items()})
