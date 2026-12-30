"""Soft ordering for additional same-grade, distinct-family comparisons."""

from collections import defaultdict

import numpy as np
from scipy.special import expit
import torch
from torch.nn.functional import softplus

from l1_encode import check
from l123_bias import balance
from l168_gate import comparisons, gate

SEED = 17301
ARMS = ('learned', 'flat', 'shuffle', 'reverse')


def auxiliary(keys, grades, family, held, teacher, seed):
    lookup = {tuple(k): i for i, k in enumerate(keys)}
    check(len(lookup) == len(keys), 'Duplicate key')
    groups = defaultdict(list)
    seen = set()
    for q, item, label in grades:
        ix = lookup[q, item]
        check(ix not in seen, 'Duplicate grade')
        seen.add(ix)
        if not held[ix] and np.isfinite(teacher[ix]):
            groups[q, label].append(ix)
    rng = np.random.default_rng(seed)
    shuffled = np.full_like(teacher, np.nan)
    chunks = []
    for rows in groups.values():
        if len(rows) < 2:
            continue
        ids = np.asarray(rows)
        shuffled[ids] = rng.permutation(teacher[ids])
        u, v = np.triu_indices(len(rows), 1)
        chunks.append(np.column_stack((ids[u], ids[v])))
    a, b = np.concatenate(chunks).T
    diff = family[keys[a, 1]] != family[keys[b, 1]]
    i, j = a[diff], b[diff]
    check(len(i) and not held[i].any() and not held[j].any(), 'Auxiliary leak')
    prob = expit(teacher[i] - teacher[j])
    other = expit(shuffled[i] - shuffled[j])
    check(np.isfinite(other).all() and np.isfinite(prob).all(), 'Missing score')
    targets = dict(learned=prob, flat=np.full(len(i), .5), shuffle=other, reverse=1. - prob)
    return i, j, targets, dict(all_pairs=len(a), pairs=len(i), queries=len(np.unique(keys[i, 0])),
                               confidence=float(np.abs(prob - .5).mean()))


def fit(design, terms, base, db, held, aux, arm, steps=64):
    check(arm in ARMS, 'Unknown target')
    device = design[0].device
    a, b, primary = comparisons(db, held, False)
    rms = np.sqrt(primary @ np.square(base[a] - base[b]))
    check(np.isfinite(rms) and rms > 0., 'Baseline')
    u, v, targets, _ = aux
    check(not held[u].any() and not held[v].any(), 'Training overlap')
    mass = .5 * np.r_[primary, balance(db['group'][u])]
    goal = np.r_[np.ones(len(a)), targets[arm]]
    i, j = np.r_[a, u], np.r_[b, v]
    row, index, impact = terms
    used = ~held[row]
    row, index, i, j = [torch.as_tensor(v, device=device, dtype=torch.long)
                        for v in (row[used], index[used], i, j)]
    alpha, beta, wt, target = [torch.as_tensor(v, device=device, dtype=torch.float32)
                               for v in (base / rms, impact[used] / rms, mass, goal)]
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
            losses.append([objective.item(), (wt[:len(a)] @ cost[:len(a)]).item() * 2.,
                           (wt[len(a):] @ cost[len(a):]).item() * 2.])
        if step == steps:
            break
        objective.backward()
        optimizer.step()
    check(np.isfinite(losses).all() and gain.item() > 0., 'Unstable fit')
    return params.detach(), dict(loss=losses, gain=gain.item(), scale=float(rms),
                                 coef=params.detach().cpu().tolist())
