"""Cross-family comparison targets from the entire scored training slate."""

import numpy as np
from scipy.special import expit
import torch
from torch.nn.functional import softplus

from l1_encode import check
from l123_bias import balance
from l168_gate import gate

SEED = 18001
ARMS = ('learned', 'human', 'dense', 'qwen', 'shuffle')


def labels(keys, grade, family, group, held, mix, dense, qwen, seed):
    valid = ~held & (grade >= 0)
    for v in (mix, dense, qwen):
        valid &= np.isfinite(v)
    ids = np.flatnonzero(valid)
    check(len(ids) > 1, 'No teacher rows')
    ids = ids[np.argsort(keys[ids, 0], kind='stable')]
    rng = np.random.default_rng(seed)
    shuffled = np.full_like(mix, np.nan)
    rows = []
    for ix in np.split(ids, 1 + np.flatnonzero(np.diff(keys[ids, 0]))):
        if len(ix) < 2:
            continue
        shuffled[ix] = rng.permutation(mix[ix])
        a, b = np.triu_indices(len(ix), 1)
        rows.append(np.c_[ix[a], ix[b]])
    check(len(rows), 'No complete query')
    a, b = np.concatenate(rows).T
    keep = family[keys[a, 1]] != family[keys[b, 1]]
    i, j = a[keep], b[keep]
    check(len(i) > 0 and not (held[i] | held[j]).any(), 'Invalid training set')
    check(np.array_equal(group[i], group[j]), 'Component split')
    wt = balance(group[i])
    target = dict(human=.5 + .5 * np.sign(grade[i] - grade[j]))
    rms = {}
    for key, values in dict(learned=mix, dense=dense, qwen=qwen, shuffle=shuffled).items():
        diff = values[i] - values[j]
        rms[key] = float(np.sqrt(wt @ np.square(diff)))
        check(np.isfinite(rms[key]) and rms[key] > 0., 'Scale')
        target[key] = expit(diff * (rms['learned'] / rms[key]))
    info = dict(rows=len(ids), pairs=len(i), ties=int((grade[i] == grade[j]).sum()),
                queries=len(np.unique(keys[i, 0])), groups=len(np.unique(group[i])),
                rms=rms, within_family=int(len(a) - len(i)))
    return i, j, wt, target, info


def fit(design, terms, base, held, aux, arm, steps=64):
    check(arm in ARMS, 'Unknown target')
    device = design[0].device
    i, j, mass, targets, _ = aux
    rms = np.sqrt(mass @ np.square(base[i] - base[j]))
    check(np.isfinite(rms) and rms > 0., 'Baseline')
    check(not held[i].any() and not held[j].any(), 'Training overlap')
    row, index, impact = terms
    used = ~held[row]
    row, index, i, j = [torch.as_tensor(v, device=device, dtype=torch.long)
                        for v in (row[used], index[used], i, j)]
    alpha, beta, wt, target = [torch.as_tensor(v, device=device, dtype=torch.float32)
                               for v in (base / rms, impact[used] / rms, mass, targets[arm])]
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
        objective = wt @ cost + .001 * params.square().sum()
        if step in (0, steps):
            losses.append(objective.item())
        if step == steps:
            break
        objective.backward()
        optimizer.step()
    check(np.isfinite(losses).all() and gain.item() > 0., 'Unstable fit')
    return params.detach(), dict(loss=losses, gain=gain.item(), scale=float(rms),
                                 coef=params.detach().cpu().tolist())
