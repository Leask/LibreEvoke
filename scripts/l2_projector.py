"""Ridge projection onto a fixed sparse document support, without a query-time teacher."""

import numpy as np
import torch

from l2_metrics import delta

ARMS = ('Aligned', 'Prior', 'Shuffle', 'Interaction')


def cycle(n, seed):
    if n < 2:
        raise ValueError('Need two probes')
    order = np.random.default_rng(seed).permutation(n)
    perm = np.empty_like(order)
    perm[order] = np.roll(order, 1)
    return perm


def project(x, r, perm):
    """Batched independent [document, probe, supported coordinate] systems."""
    if (x.ndim != 3 or r.shape != x.shape[:2] or x.dtype != torch.double
            or r.dtype != torch.double or not torch.isfinite(x).all() or not torch.isfinite(r).all()):
        raise ValueError('Bad projection inputs')
    idx = torch.arange(x.shape[1], device=x.device)
    if not torch.equal(perm.sort().values, idx) or (perm == idx).any():
        raise ValueError('Not a derangement')
    prior = r.mean(1, keepdim=True).expand_as(r)
    rhs = torch.stack((r, prior, r[:, perm], r - prior), 2)
    energy = x.square().sum(1)
    visible = energy > 0.
    count = visible.sum(1)
    lam = torch.where(count > 0, energy.sum(1) / count.clamp_min(1), 1.)[:, None, None]
    xt = x.transpose(1, 2)
    gram = x @ xt
    gram.diagonal(dim1=1, dim2=2).add_(lam[:, 0])
    factor = torch.linalg.cholesky(gram)
    a = xt @ torch.cholesky_solve(rhs, factor)
    grad = xt @ (x @ a - rhs) + lam * a
    err = grad.abs().amax()
    gap = (a[:, :, 0] - a[:, :, 1] - a[:, :, 3]).abs().amax()
    if (not torch.isfinite(a).all() or err > 1.e-9 or gap > 1.e-9 or (a[~visible] != 0.).any()):
        raise ArithmeticError('Solution failed normal equations or additivity')
    return a, visible, err, gap


def store(values, a):
    if (values.shape != a.shape[:2] or not torch.isfinite(values).all() or (values < 0.).any()
            or not torch.isfinite(a).all() or (values.half().double() != values).any()):
        raise ValueError('Expected nonnegative FP16 postings and finite updates')
    post = values[:, :, None] * (1. + a.clamp(-.5, .5))
    out = torch.where(post > 0., post.clamp_min(2. ** -24), 0.).half().double()
    if not torch.isfinite(out).all() or ((values[:, :, None] > 0.) != (out > 0.)).any():
        raise ArithmeticError('Changed support')
    return out


def check_primal(x, r, a):
    """Direct primal equations for one title, independent of CUDA and the dual."""
    m, y = x.cpu().numpy(), r.cpu().numpy()
    lam = (m ** 2).sum() / max(1, (m != 0.).any(axis=0).sum())
    z = np.linalg.solve(m.T @ m + (lam or 1.) * np.eye(m.shape[1]), m.T @ y)
    if not np.allclose(z, a.cpu().numpy(), rtol=1.e-9, atol=1.e-9):
        raise ArithmeticError('Primal mismatch')


def judge(metrics, costs):
    controls = ('zero', 'Prior', 'Shuffle')
    if set(metrics) != {'A', 'B'} or set(costs) != set(metrics):
        raise ValueError('Both directions required')
    work = True
    for k, arms in metrics.items():
        if not {'zero', *ARMS} <= set(arms) or set(costs[k]) != {'zero', *ARMS}:
            raise ValueError('Missing controls')
        work &= all(v == costs[k]['zero'] for v in costs[k].values())
    effects = {}
    for key in ('A', 'B', 'pooled'):
        folds = 'AB' if key == 'pooled' else key
        effects[key] = {}
        for arm in metrics['A']:
            if arm == 'Aligned':
                continue
            effects[key][arm] = {}
            for label in ('known', 'ndcg', 'strict', 'mse'):
                x, y = (np.concatenate([metrics[f][a][label] for f in folds])
                        for a in ('Aligned', arm))
                if x.shape != y.shape or not np.array_equal(np.isnan(x), np.isnan(y)):
                    raise ValueError('Different denominators')
                keep = ~np.isnan(x)
                effects[key][arm][label] = delta(x[keep], y[keep])
    pool = effects['pooled']
    checks = dict(
        work=work,
        mse=all(effects[f][a]['mse']['mean'] < 0. for f in 'AB' for a in controls),
        margin=min(pool[a]['ndcg']['mean'] for a in controls) >= .001,
        lower=pool['zero']['ndcg']['ci'][0] > 0.,
        directions=min(effects[f]['zero']['ndcg']['mean'] for f in 'AB') > 0.,
        retention=min(pool['zero'][k]['mean'] for k in ('known', 'strict')) >= -.002)
    return dict(effects=effects, checks=checks, advance=all(checks.values()))
