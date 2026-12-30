"""Learn one document salience vector in two frozen spaces."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l1_encode import check
from l168_gate import comparisons, gate

SEED = 19701
ARMS = ('learned', 'permuted', 'untied')


def heads(params, arm, perm):
    check(arm in ARMS and len(params) == (2 if arm == 'untied' else 1), 'Head layout')
    return params[0], params[0][perm] if arm == 'permuted' else params[-1]


def train(designs, contributions, base, db, held, arm, steps=64):
    device = designs[0][0].device
    width = designs[0][0].shape[1]
    i, j, mass = comparisons(db, held, False)
    rms = np.sqrt(mass @ np.square(base[i] - base[j]))
    check(np.isfinite(rms) and rms > 0., 'Margin scale')

    def floats(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    def ids(x):
        return torch.as_tensor(x, device=device, dtype=torch.long)

    terms = []
    for row, index, impact in contributions:
        ok = ~held[row]
        terms.append((ids(row[ok]), ids(index[ok]), floats(impact[ok] / rms)))
    i, j, weight, offset = ids(i), ids(j), floats(mass), floats(base / rms)
    size = 2 if arm == 'untied' else 1
    params = torch.zeros((size, width), device=device, requires_grad=True)
    gain = torch.ones((), device=device, requires_grad=True)
    perm = ids(np.random.default_rng(SEED).permutation(width))
    optimizer = torch.optim.Adam([params, gain], lr=.003)
    losses = []
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        pred = offset
        coef = heads(params, arm, perm)
        for state, w, (r, ix, scale) in zip(designs, coef, terms, strict=True):
            pred = pred.index_add(0, r, scale * gate(state, w, 'learned')[ix])
        loss = weight @ softplus(gain * (pred[j] - pred[i])) + .001 * params.square().sum() / size
        if step in (0, steps):
            losses.append(loss.item())
        if step == steps:
            break
        loss.backward()
        optimizer.step()
    check(np.isfinite(losses).all() and gain.item() > 0., 'Unstable fit')
    pair = tuple(w.detach() for w in coef)
    return pair, dict(loss=losses, scale=float(rms), gain=gain.item(), coef=params.detach().cpu().tolist())


def movement(before, after, keep):
    a, b = before[keep].astype(float), after[keep].astype(float)
    check(np.all(a > 0.) and np.all(b > 0.) and a.size, 'Positive held support')
    return float(np.abs(a - b).sum() / a.sum())
