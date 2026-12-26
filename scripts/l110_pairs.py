"""Query-balanced boundary training. Human grades alone set direction."""

import numpy as np
import torch

from l1_encode import check
from l19_eval import DISCOUNT

ARMS = ('U', 'B', 'G', 'S', 'D', 'V')
MARGIN = .25


def mass(weight):
    return weight / np.maximum(weight.sum((1, 2), keepdims=True), 1.e-12)


def priorities(base, y, known, teacher, leverage):
    valid = known[:, :, None] & known[:, None, :] & (y[:, :, None] > y[:, None, :])
    ranks = np.argsort(np.argsort(-base, axis=1, kind='stable'), axis=1)
    discount = np.r_[DISCOUNT, 0.][np.minimum(10, ranks)]
    size = np.abs(discount[:, :, None] - discount[:, None, :])
    gain = np.maximum(0., y[:, :, None] - y[:, None, :])
    uniform = mass(valid)
    boundary = mass(.2 * uniform + .8 * mass(valid * gain * size))
    r, i, j = np.where(valid)
    gap = base[r, i] - base[r, j]
    check(len(gap) > 0, 'No judged pairs')
    buckets = np.column_stack([y[r, i], y[r, j], np.digitize(gap, [-1., 0., .25, 1.]),
                               ranks[r, i] < 10, ranks[r, j] < 10])
    _, groups = np.unique(buckets, axis=0, return_inverse=True)
    agree = teacher[r, i] > teacher[r, j]
    swapped = agree.copy()
    rng = np.random.default_rng(11007)
    for k in np.unique(groups):
        take = np.flatnonzero(groups == k)
        swapped[take] = rng.permutation(agree[take])

    def tilt(flag):
        w = boundary.copy()
        w[r, i, j] *= np.where(flag, 2., .5)
        return mass(w)

    median = np.median(leverage[valid])
    inv = (median / np.maximum(leverage, 1.e-12)).clip(.5, 2.)
    weights = dict(U=uniform, B=boundary, G=tilt(agree), S=tilt(swapped),
                   D=boundary, V=mass(boundary * inv))
    active = len(np.unique(r))
    info = dict(active=active, pairs=len(r), agree=int(agree.sum()), buckets=len(np.unique(groups)),
                shuffled=int((swapped != agree).sum()), deficient=int((gap < MARGIN).sum()),
                prior_correct=int((gap > 0.).sum()), sensitivity=float(median),
                variation=float(np.abs(weights['G'] - weights['S']).sum() / (2 * active)))
    return {k: w * len(y) / active for k, w in weights.items()}, info


def loss(score, w):
    deficit = (MARGIN - (score[:, :, None] - score[:, None, :])).clamp_min(0.)
    clipped = deficit.clamp_max(MARGIN)
    return ((deficit - clipped / 2.) * (clipped / MARGIN) * w).sum() / len(score)


def count(score, base, w):
    def correct(s):
        return (s[:, :, None] > s[:, None, :]) & (w > 0)

    was = correct(base)
    now = correct(score)
    return dict(fixed=int((now & ~was).sum()), lost=int((was & ~now).sum()),
                net=int(now.sum() - was.sum()), risk=float(loss(score, w)))


def conflict(semantic, base, ids, weight):
    """Diagnostic relaxations on FIT, not deployable and not exact optima."""
    _, reverse = np.unique(ids, return_inverse=True)
    reverse = reverse.reshape(ids.shape)
    out = dict(products=int(reverse.max() + 1), baseline=count(base, base, weight))
    for name, index in [('independent', np.arange(ids.size).reshape(ids.shape)),
                        ('shared', reverse)]:
        ix = torch.tensor(index, dtype=torch.long, device=base.device)
        v = torch.zeros(int(index.max()) + 1, device=base.device, requires_grad=True)
        opt = torch.optim.Adam([v], lr=.015)
        for _ in range(160):
            risk = loss(base + v[ix] * semantic, weight)
            opt.zero_grad(set_to_none=True)
            risk.backward()
            opt.step()
            with torch.no_grad():
                v.clamp_(-.25, .25)
        out[name] = count(base + v.detach()[ix] * semantic, base, weight)
    return out
