"""L1.14: estimate a relative, not absolute, correction at fixed Q64."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from l1_encode import check
from l112_data import device
from l112_head import channels

CUT = .01
STEPS = 96
LR = .003
ARMS = ('K', 'T', 'I', 'G', 'R')


def groups(fit):
    row = fit['row']
    group = np.empty(len(fit['ids']), dtype=int)
    group[row] = np.repeat(fit['g'], 2)
    check(np.array_equal(group[row], np.repeat(fit['g'], 2)), 'Split query')
    labels = np.unique(group)
    rng = np.random.default_rng(11401)
    folds = rng.permutation(len(labels)) % 5
    return group, folds[np.searchsorted(labels, group)]


def balance(group, use):
    _, idx, count = np.unique(group, return_inverse=True, return_counts=True)
    support = np.bincount(idx, weights=use, minlength=len(count))
    check(support.sum() > 0, 'Empty training split')
    weight = use / np.maximum(1., support[idx])
    return weight / weight.sum()


def relative(fit):
    q = fit['strength'].astype('d')
    _, idx, count = np.unique(fit['origins'].ravel(), return_inverse=True, return_counts=True)
    # Scope origins locally even if a token bank reuses offsets.
    ids = np.repeat(np.arange(len(q)), q.shape[1]) * len(count) + idx
    _, ix, freq = np.unique(ids, return_inverse=True, return_counts=True)
    n = freq[ix].reshape(q.shape)
    total = np.bincount(ix, weights=q.ravel())[ix].reshape(q.shape)
    return np.stack((np.log(q), np.log(q / q.mean(1, keepdims=True)),
                     np.log(n), np.log(total), np.log(q / total),
                     np.log(q * n / total)), axis=-1)


def packs(fit, v):
    fields = device(relative(fit), v.device)
    out = {'K': fields, 'T': torch.cat((fields, device(fit['base'], v.device)), 2)}
    for arm in ('I', 'G'):
        _, full, _, _ = channels(fit, v, None, arm, 11402)
        out[arm] = torch.cat((fields, full.reshape(len(fields), 64, -1)), 2)
    return out


def corpus(fit, docs, keep):
    """No held-out product family contributes even an unlabeled vector."""
    d = docs[keep].astype('d')
    mean = np.asarray(d.mean(0)).ravel()
    second = np.asarray(d.power(2).mean(0)).ravel()
    sd = np.sqrt(np.maximum(0., second - mean ** 2))
    df = d.getnnz(axis=0) / d.shape[0]
    stats = np.column_stack((df, mean, sd))[fit['atoms']]
    return np.log1p(1000 * stats), fit['strength'] * stats[:, :, 2]


def network(width, n):
    layers = [nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, n)]
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


def outputs(model, x):
    raw = model(x)
    if raw.shape[-1] == 1:
        return {'share': raw.squeeze(-1).log_softmax(1)}
    # Four independent blocks, one hidden layer per task.
    return dict(share=raw[:, :, 0].log_softmax(1), sign=raw[:, :, 1],
                budget=raw[:, :, 2].mean(1), direct=.25 * raw[:, :, 3].tanh())


class Independent(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = nn.ModuleList(network(width, 1) for _ in range(4))

    def forward(self, x):
        return torch.cat([h(x) for h in self.heads], dim=-1)


def objective(pred, u, weight, active):
    budget = u.abs().sum(1)
    target = u.abs() / budget.clamp_min(1.e-12)[:, None]
    loss = {'share': -(active @ (target * pred['share']).sum(1))}
    if 'sign' in pred:
        orientation = F.softplus(-u.sign() * pred['sign'])
        loss['sign'] = active @ (target * orientation).sum(1)
        loss['budget'] = weight @ (pred['budget'] - budget / 16.).square()
        loss['direct'] = weight @ ((pred['direct'] - u) * 4.).square().mean(1)
    return loss


def learn(x, target, group, train, test, joint, seed, steps=STEPS):
    check(not (train & test).any(), 'Row overlap')
    check(not np.intersect1d(group[train], group[test]).size, 'Group overlap')
    torch.manual_seed(seed)
    dev = x.device
    data = x[train]
    mu = data.mean((0, 1))
    scale = data.std((0, 1)).clamp_min(.0001)
    data = (data - mu) / scale
    model = (Independent(x.shape[2]) if joint else network(x.shape[2], 1)).to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=LR)
    y = target[train]
    weight = device(balance(group[train], np.ones(len(y))), dev)
    active = device(balance(group[train], abs(y).sum(1) >= CUT), dev)
    u = device(y, dev)
    trace = {}
    for step in range(steps):
        loss = objective(outputs(model, data), u, weight, active)
        optim.zero_grad(set_to_none=True)
        sum(loss.values()).backward()
        optim.step()
        for name, value in loss.items():
            trace.setdefault(name, []).append(value.detach())
    with torch.no_grad():
        pred = outputs(model.eval(), (x[test] - mu) / scale)
        pred['share'] = pred['share'].double().exp()
        if joint:
            pred['sign'] = torch.where(pred['sign'] >= 0., 1., -1.)
            pred['budget'] = pred['budget'].clamp(0., 1.) * 16.
        estimates = {k: v.cpu().numpy().astype('d') for k, v in pred.items()}
    curves = {k: torch.stack(v).cpu().tolist() for k, v in trace.items()}
    check(all(np.isfinite(v).all() for v in [*curves.values(), *estimates.values()]), 'Fit')
    state = dict(weights=model.cpu().state_dict(), mu=mu.cpu(), scale=scale.cpu())
    return estimates, state, curves
