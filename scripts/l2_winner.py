"""Mass-conserving importance on immutable sparse query routes."""

import numpy as np
import torch
from torch.nn.functional import normalize, softplus

from l2_metrics import delta


ARMS = ('Static', 'Context', 'Shuffle', 'Reverse', 'Winner')
RADIUS = .125


def condition(arm, h, mask, order):
    if arm not in ARMS:
        raise ValueError('Unknown control')
    if arm == 'Static':
        fixed = torch.zeros_like(h)
        fixed[..., 0] = 1.
        return fixed
    if arm == 'Context':
        return normalize((h * mask[..., None]).sum(1), dim=1)[:, None, :].expand_as(h)
    if arm == 'Shuffle':
        return h.gather(1, order[..., None].expand_as(h))
    return h


def emit(w, h, e, matrix):
    z = ((h @ matrix) * e).sum(2)
    mean = (z * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)
    return w * (1. + z - mean)


def problem(n, y, docs, bias, scale):
    owners = np.repeat(np.arange(len(n)), n)
    p, q, weight = [], [], []
    for width, b in zip(n, n.cumsum(), strict=True):
        g = y[b - width:b]
        i, j = np.where(g[:, None] > g)
        if not len(i):
            raise ValueError('No strict pairs')
        p.extend(i + b - width)
        q.extend(j + b - width)
        weight.extend([1. / (len(n) * len(i))] * len(i))
    device = docs.device
    ids = torch.as_tensor(owners, device=device)
    i, j = [torch.as_tensor(a, device=device) for a in (np.array(p), np.array(q))]
    coeff = torch.as_tensor(weight, dtype=docs.dtype, device=device)

    def loss(w, reverse):
        scores = (docs * w[ids]).sum(1) / scale + bias
        diff = scores[j] - scores[i]
        return softplus(-diff if reverse else diff) @ coeff

    return loss, len(p)


def solve(w, h, e, loss, reverse=False):
    m = torch.zeros((h.shape[-1], e.shape[-1]), dtype=w.dtype, device=w.device)
    log = []
    for k in range(65):
        m.requires_grad_(True)
        value = loss(emit(w, h, e, m), reverse)
        g, = torch.autograd.grad(value, m)
        with torch.no_grad():
            best = -RADIUS * g / g.norm().clamp_min(1.e-20)
            gap = ((m - best) * g).sum()
            log.append([value.item(), gap.item(), m.norm().item()])
            if k < 64:
                m = m.lerp(best, 2. / (k + 2))
    if not np.isfinite(log).all() or min(row[1] for row in log) < -1.e-10 or log[0][1] <= 0.:
        raise ValueError('First-order check failed')
    return m.detach(), log


def assess(table, fitted):
    if set(table) != {*ARMS, 'Weight', 'zero'} or set(table) != set(fitted):
        raise ValueError('Incomplete screen')
    effects = {}
    for arm, values in table.items():
        if arm == 'Winner':
            continue
        row = {}
        for label, a, b in zip(('known', 'ndcg', 'strict'), table['Winner'], values, strict=True):
            valid = np.isfinite(a)
            if not np.array_equal(valid, np.isfinite(b)):
                raise ValueError('Denominator drift')
            row[label] = delta(a[valid], b[valid])
        effects[arm] = row
    gain = effects['Weight']['ndcg']
    checks = dict(
        fit=fitted['Winner']['strict'] - fitted['Weight']['strict'] >= .002
        and fitted['Winner']['strict'] > fitted['Shuffle']['strict'],
        transfer=gain['mean'] >= .001 and gain['ci'][0] > 0.,
        controls=min(v['ndcg']['mean'] for v in effects.values()) > 0.,
        preserve=min(effects[k][m]['mean'] for k in ('Weight', 'zero') for m in ('known', 'strict')) >= -.002)
    return dict(checks=checks, effects=effects, advance=all(checks.values()))
