"""One-step gradients disentangling locality from sample weights."""

import numpy as np
import torch

from l1_encode import check
from l177_firststep import direction

ARMS = ('learned', 'pooled', 'local_pool', 'shuffle', 'plain')


def influence(m, wt, tau, arm):
    check(arm in ARMS and tau > 0., 'Mode or scale')
    mass = torch.ones_like(wt) / len(wt) if arm in ('pooled', 'local_pool') else wt
    if arm in ('pooled', 'plain'):
        w = mass * torch.sigmoid(-m)
    else:
        w = mass * torch.sigmoid(-m / tau) * torch.sigmoid(m / tau)
    check(w.sum().item() > 0., 'No active influence')
    return w / w.sum()


def solve(f, terms, base, ordinary, scale, prior):
    h, _, owner, wt, perm, n = f
    row, index, impact = terms
    x = h.double()
    device = x.device
    wt = wt.double()
    row, ix = [torch.as_tensor(v, dtype=torch.long, device=device) for v in (row, index)]
    factor = torch.as_tensor(impact, device=device, dtype=torch.float64) * (.25 / scale)
    start = torch.as_tensor(base, device=device, dtype=torch.float64) / scale
    pairs, mass = ordinary
    i, j = pairs.T
    m = start[i] - start[j]

    def response(t):
        mean = t.new_zeros(n).index_add(0, owner, wt * t)
        y = torch.cat([t - mean[owner], t.new_zeros(1)])
        y = torch.zeros_like(start).index_add(0, row, y[ix] * factor)
        return y[i] - y[j]

    source = x.new_tensor(prior['coef'])
    step = float(prior['step'])
    tau = torch.sqrt(mass @ response(torch.tanh(x @ source)).square()).item()
    out = dict(tau=tau, step=step)
    for key in ARMS:
        weights = influence(m, mass, tau, key)
        t = x.new_zeros(len(x), requires_grad=True)
        objective = weights @ response(t[perm] if key == 'shuffle' else t)
        gradient = x.T @ torch.autograd.grad(objective, t)[0]
        coef = step * direction(gradient)
        if key == 'plain':
            check(torch.allclose(source, coef, rtol=1.e-5, atol=1.e-7), 'Direction drift')
            coef = source
        out[key] = dict(coef=coef.float().cpu().tolist(), norm=coef.norm().item(),
                        effective=1. / weights.square().sum().item(),
                        near=weights[m.abs() <= tau].sum().item())
    return out


def movement(d, new, ids):
    ix = np.unique(ids)
    a, b = d[ix], new[ix]
    check(np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices), 'Support')
    absolute = np.abs(a.data.astype(float) - b.data)
    return dict(count=len(ix), moved=float(absolute.sum() / (2. * a.data.sum(dtype=float))),
                changed=int((absolute > 0.).sum()))
