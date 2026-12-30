"""Conditional grade-assignment likelihood for ordinary preferences."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l1_encode import check
from l168_gate import comparisons, gate

SEED = 17501
ARMS = ('learned', 'shuffle', 'weight', 'metric')
METRIC = np.array([0., .01, .1, 1.])


def ordinal(keys, grades):
    level = np.full(len(keys), -1, int)
    lookup = {tuple(k): i for i, k in enumerate(keys)}
    check(len(lookup) == len(keys), 'Duplicate keys')
    for q, item, val in grades:
        i = lookup[q, item]
        j = int(np.argmin(abs(METRIC - val)))
        check(level[i] < 0 and abs(METRIC[j] - val) < 1.e-7, 'Invalid grade')
        level[i] = j
    return level


def scales(level, keys, i, j, wt, seed):
    check((level[i] > level[j]).all() and level[j].min() >= 0, 'Invalid preference')
    group = keys[i, 0]
    check(np.array_equal(group, keys[j, 0]), 'Query mix')
    gap = (level[i] - level[j]).astype(float)
    order = np.argsort(group, kind='stable')
    rng = np.random.default_rng(seed)
    alt = gap.copy()
    for g in np.split(order, 1 + np.flatnonzero(np.diff(group[order]))):
        alt[g] = rng.permutation(gap[g])
    metric = METRIC[level[i]] - METRIC[level[j]]
    check(np.isclose(wt @ gap, wt @ alt), 'Permutation changed mass')
    return dict(learned=gap / (wt @ gap), weight=gap / (wt @ gap),
                shuffle=alt / (wt @ alt), metric=metric / (wt @ metric))


def risk(z, scale, weighted):
    if weighted:
        return scale * softplus(-z)
    return softplus(-z * scale)


def bins(db, scores, level, mask):
    ix = db['ordinary']
    i, j = ix[mask[ix[:, 0]]].T
    code = 4 * level[i] + level[j]
    check(level[j].min() >= 0 and (level[i] > level[j]).all(), 'Grade split')
    table = dict(n=np.bincount(code, minlength=16).tolist())
    for key, s in scores.items():
        table[key] = np.bincount(code[s[i] > s[j]], minlength=16).tolist()
    return table


def fit(design, terms, base, db, held, factors, arm, steps=64):
    check(arm in ARMS, 'Unknown target')
    device = design[0].device
    i, j, mass = comparisons(db, held, False)
    rms = np.sqrt(mass @ np.square(base[i] - base[j]))
    check(np.isfinite(rms) and rms > 0., 'Baseline')
    scale = torch.as_tensor(factors[arm], device=device, dtype=torch.float32)
    row, index, impact = terms
    used = ~held[row]
    row, index, i, j = [torch.as_tensor(v, device=device, dtype=torch.long)
                        for v in (row[used], index[used], i, j)]
    alpha, beta, wt = [torch.as_tensor(v, device=device, dtype=torch.float32)
                       for v in (base / rms, impact[used] / rms, mass)]
    params = torch.zeros(design[0].shape[1], device=device, requires_grad=True)
    gain = torch.ones((), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([params, gain], lr=.003)
    losses = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        adjustment = gate(design, params, 'learned')
        values = alpha.index_add(0, row, beta * adjustment[index])
        z = gain * (values[i] - values[j])
        objective = wt @ risk(z, scale, arm == 'weight') + .001 * params.square().sum()
        if step in (0, steps):
            losses.append(objective.item())
        if step == steps:
            break
        objective.backward()
        optimizer.step()
    check(np.isfinite(losses).all() and gain.item() > 0., 'Unstable fit')
    return params.detach(), dict(loss=losses, gain=gain.item(), scale=float(rms),
                                 coef=params.detach().cpu().tolist())
