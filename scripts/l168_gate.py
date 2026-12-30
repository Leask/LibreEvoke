"""Within-item token gates with exact positive postings at evaluation."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l1_encode import check
from l123_bias import balance

ARMS = ('learned', 'shuffle', 'sketch', 'prior', 'full', 'mixed')
SEED = 16801


def features(x, pos, owner, h, device):
    valid = pos >= 0
    mass = np.bincount(pos[valid], x.data[valid])
    total = np.bincount(owner, mass, minlength=x.shape[0])
    check(len(mass) == len(h) and (mass > 0.).all(), 'No positive token')
    w = mass / total[owner]
    permutation = np.arange(len(owner))
    rng = np.random.default_rng(SEED)
    for group in np.split(permutation, 1 + np.flatnonzero(np.diff(owner))):
        rng.shuffle(group)
    check(np.array_equal(owner[permutation], owner), 'Permutation leak')
    hs = torch.tensor(h, dtype=torch.float32, device=device)
    hs.div_(hs.norm(dim=1, keepdim=True).clamp_min(1.e-8) / np.sqrt(hs.shape[1]))
    proj = np.linalg.qr(np.random.default_rng(SEED).normal(size=(hs.shape[1], 48)))[0]
    low = hs @ torch.as_tensor(proj, dtype=hs.dtype, device=device)
    return (hs, low, torch.as_tensor(owner, device=device, dtype=torch.long),
            torch.as_tensor(w, device=device, dtype=hs.dtype),
            torch.as_tensor(permutation, device=device), x.shape[0])


def gate(design, weight, arm):
    h, low, owner, mass, perm, n = design
    t = torch.tanh((low if arm == 'sketch' else h) @ weight)
    if arm == 'shuffle':
        t = t[perm]
    avg = t.new_zeros(n).index_add(0, owner, t * mass)[owner]
    shift = t if arm == 'full' else avg if arm == 'prior' else t - avg
    return torch.cat([.25 * shift, t.new_zeros(1)])


def comparisons(db, held, mixed):
    tasks = []
    for key in (('ordinary', 'dual') if mixed else ('ordinary',)):
        a = db[key]
        a = a[~held[a[:, 0]]]
        check(len(a) > 0 and not held[a].any(), 'Training split')
        i, j = a[:, ::2].ravel(), a[:, 1::2].ravel()
        tasks.append((i, j, balance(db['group'][i])))
    a, b, wt = (np.concatenate(v) for v in zip(*tasks, strict=True))
    return a, b, wt / len(tasks)


def contributions(d, pos, keys, hit):
    row, col, left, right = hit
    index = d.copy()
    index.data = np.arange(1, d.nnz + 1, dtype=np.int32)
    where = np.asarray(index[keys[row, 1], col]).ravel() - 1
    check((where >= 0).all() and np.array_equal(d.data[where], right), 'Slot lookup')
    return row, pos[where], left.astype(float) * right


def fit(design, terms, base, db, held, arm, steps=64):
    check(arm in ARMS, 'Unknown arm')
    device = design[0].device
    i, j, mass = comparisons(db, held, arm == 'mixed')
    rms = np.sqrt(mass @ np.square(base[i] - base[j]))
    check(np.isfinite(rms) and rms > 0., 'Baseline')
    row, index, impact = terms
    used = ~held[row]
    row, index, i, j = [torch.as_tensor(v, device=device, dtype=torch.long)
                        for v in (row[used], index[used], i, j)]
    alpha, beta, wt = [torch.as_tensor(v, device=device, dtype=torch.float32)
                       for v in (base / rms, impact[used] / rms, mass)]
    width = design[1 if arm == 'sketch' else 0].shape[1]
    params = torch.zeros(width, device=device, requires_grad=True)
    gain = torch.ones((), device=device, requires_grad=True)
    optimizer = torch.optim.Adam([params, gain], lr=.003)
    losses = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        adjustment = gate(design, params, arm)
        values = alpha.index_add(0, row, beta * adjustment[index])
        objective = wt @ softplus(gain * (values[j] - values[i])) + .001 * params.square().sum()
        if step in (0, steps):
            losses.append(objective.item())
        if step == steps:
            break
        objective.backward()
        optimizer.step()
    check(np.isfinite(losses).all() and gain.item() > 0., 'Unstable fit')
    return params.detach(), dict(loss=losses, gain=gain.item(), scale=float(rms),
                                 coef=params.detach().cpu().tolist())


def encode(x, pos, adjustment, center):
    shift = adjustment.detach().cpu().numpy().astype(float)
    check(shift[-1] == 0. and np.abs(shift).max() <= .500001, 'Gate range')
    out = x.copy()
    values = x.data.astype(float) * (1. + shift[pos])
    if center:
        diff = np.add.reduceat(values - x.data, x.indptr[:-1])
        total = np.add.reduceat(x.data.astype(float), x.indptr[:-1])
        check(np.max(abs(diff) / total) < 1.e-5, 'Mass conservation')
    out.data[:] = values.astype('e')
    check(np.isfinite(out.data).all() and out.data.min() > 0., 'Lost posting')
    return out
