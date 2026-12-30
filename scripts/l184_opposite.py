"""Cross-intent conditional losses with matched exposure controls."""

import numpy as np
from scipy.special import expit
import torch
from torch.nn.functional import softplus

from l1_encode import check
from l123_bias import balance
from l168_gate import gate

ARMS = ('learned', 'scramble', 'common', 'repeat')
SEED = 18401


def inputs(rect, group, held, teacher, seed):
    check(not held[rect].any() and len(rect), 'Training rectangle')
    check((group[rect] == group[rect[:, :1]]).all(), 'Group split')
    m = teacher[rect[:, ::2]] - teacher[rect[:, 1::2]]
    check(np.isfinite(m).all(), 'Missing teacher')
    x, y = m.T
    direction = x - y
    sign = np.random.default_rng(seed).choice([-1., 1.], size=len(rect))
    targets = dict(learned=expit(direction), common=expit(x + y),
                   scramble=expit(direction * sign), repeat=expit(m))
    return rect, balance(group[rect[:, 0]]), targets


def risk(m, t, arm):
    if arm == 'repeat':
        return (softplus(m) - t * m).mean(1)
    a, b = m.T
    z = a + b if arm == 'common' else a - b
    return softplus(z) - t * z


def fit(design, terms, base, held, aux, extra, arm, steps=64):
    check(arm in ARMS, 'Unknown mode')
    rect, mass_r, y = extra
    check(not held[rect].any(), 'Held rectangle')
    device = design[0].device
    ids = torch.as_tensor(rect, device=device, dtype=torch.long)
    wr, yr = [torch.as_tensor(z, device=device, dtype=torch.float32)
              for z in (mass_r, y[arm])]
    i, j, mass, targets, _ = aux
    rms = np.sqrt(mass @ np.square(base[i] - base[j]))
    check(np.isfinite(rms) and rms > 0., 'Baseline')
    check(not held[i].any() and not held[j].any(), 'Training overlap')
    row, index, impact = terms
    used = ~held[row]
    row, index, i, j = [torch.as_tensor(v, device=device, dtype=torch.long)
                        for v in (row[used], index[used], i, j)]
    alpha, beta, wt, target = [torch.as_tensor(v, device=device, dtype=torch.float32)
                               for v in (base / rms, impact[used] / rms, mass, targets['learned'])]
    params = torch.zeros(design[0].shape[1], device=device, requires_grad=True)
    gain = torch.ones((), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([params, gain], lr=.003)
    losses = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        adjustment = gate(design, params, 'learned')
        values = alpha.index_add(0, row, beta * adjustment[index])
        z = gain * (values[i] - values[j])
        cost = softplus(z) - target * z
        margins = gain * (values[ids[:, ::2]] - values[ids[:, 1::2]])
        primary = wt @ cost
        secondary = wr @ risk(margins, yr, arm)
        objective = .5 * (primary + secondary) + .001 * params.square().sum()
        if step in (0, steps):
            losses.append([objective.item(), primary.item(), secondary.item()])
        if step == steps:
            break
        objective.backward()
        optimizer.step()
    check(np.isfinite(losses).all() and gain.item() > 0., 'Unstable fit')
    return params.detach(), dict(loss=losses, gain=gain.item(), scale=float(rms),
                                 coef=params.detach().cpu().tolist())
