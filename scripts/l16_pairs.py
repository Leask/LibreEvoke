"""Same-query, matched-margin supervision and antisymmetric preferences."""

import numpy as np
import torch
from torch import nn

from l1_encode import check
from l13_scores import SIZE
from l14_rank import view

I, J = np.triu_indices(SIZE, k=1)
I, J = I[I < 10], J[I < 10]
ARMS = ('B', 'N', 'U', 'D', 'M', 'P', 'W')


def balanced(mask, signs):
    pos = mask & (signs > 0)
    neg = mask & (signs < 0)
    a, b = pos.sum(1, keepdims=True), neg.sum(1, keepdims=True)
    return .5 * (pos / np.maximum(a, 1) + neg / np.maximum(b, 1)) * (a * b > 0)


def design(ds):
    ids = ds['ids']
    valid = (ids >= 0) & ds['judged']
    gap = ds['start'][:, I] - ds['start'][:, J]
    signs = np.sign(ds['gains'][:, I] - ds['gains'][:, J])
    check(np.min(gap[valid[:, I] & valid[:, J]]) >= -1.e-6, 'Unordered base')
    known = valid[:, I] & valid[:, J] & (signs != 0)
    close = known & (gap < .5)
    cell = np.digitize(gap, [.1, .25]) * 2 + (J >= 10)
    weights = sum(balanced(close & (cell == k), signs) for k in range(6))
    weights /= np.maximum(weights.sum(1, keepdims=True), 1.)
    eligible = weights.sum(1) > 0
    regular = balanced(close, signs) * eligible[:, None]
    return dict(sign=signs, gap=gap, cell=cell, eligible=eligible, matches=weights,
                regular=regular, known=known, close=close)


def support(d):
    w = d['matches']
    out = {}
    for key, sign in [('keep', 1), ('flip', -1)]:
        v = w * (d['sign'] == sign)
        if v.sum():
            out[key] = dict(n=int((v > 0).sum()), gap=float((v * d['gap']).sum() / v.sum()),
                            first=float((v * (I + 1)).sum() / v.sum()),
                            second=float((v * (J + 1)).sum() / v.sum()))
    return dict(out, n=int(d['eligible'].sum()), total=len(w))


def shuffle(signs, cell, seed):
    flips = np.random.default_rng(seed + 1600).choice([-1, 1], (len(cell), 6))
    return signs * np.take_along_axis(flips, cell, axis=1)


def inputs(ds, arm):
    valid = ds['ids'] >= 0
    x = view(ds, 'XA').astype('f')
    if arm == 'B':
        x.fill(0.)
        x[:, :, 0] = ds['start']
        x[:, :, 1] = np.arange(SIZE) / SIZE
    return np.where(valid[:, :, None], x, 0.)


def network(width):
    net = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 17))
    with torch.no_grad():
        net[-1].weight[0].zero_()
        net[-1].bias[0].zero_()
    return net


def project(edge, valid):
    """Complete-graph least-squares potential; no judgment mask."""
    mask = valid[:, :, None] & valid[:, None, :]
    edge = edge.masked_fill(~mask, 0.)
    potential = edge.sum(2) / valid.sum(1, keepdim=True).clamp_min(1)
    return edge, potential


def forward(model, x, valid, arm):
    out = model(x)
    a, b = out[:, :, 1:9], out[:, :, 9:]
    raw = out[:, :, :1]
    if arm != 'D':
        raw = raw + torch.bmm(a, b.transpose(1, 2)) / np.sqrt(8.)
    return project(raw - raw.transpose(1, 2), valid)


def pair_delta(r):
    return r[:, :, None] - r[:, None, :]
