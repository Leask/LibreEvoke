"""List-level exposure constraints on hybrid scores, with no inference changes."""

import numpy as np
from scipy.special import expit
import torch

from l2_metrics import GAIN, one

ARMS = ('Head', 'Linear')


def exposure(score, discounts, grades=None):
    # Equal keys receive their mean rank discount, including at the cut.
    order = np.argsort(-score, kind='stable')
    if grades is not None:
        order = order[np.argsort(-grades[order], kind='stable')]
    split = np.diff(score[order]) != 0
    if grades is not None:
        split |= np.diff(grades[order]) != 0
    starts = np.r_[0, 1 + np.flatnonzero(split)]
    counts = np.diff(np.r_[starts, len(order)])
    p = np.empty(len(order))
    p[order] = np.repeat(np.add.reduceat(discounts, starts) / counts, counts)
    return p


def hinge(z, g, d):
    adjusted = z - g
    adversary = exposure(adjusted, d)
    oracle = exposure(z, d, g)
    direction = (adversary - oracle) / (oracle @ g)
    return float(adjusted @ direction), direction


def signals(z, y):
    if (z.ndim != 1 or z.shape != y.shape or not np.isfinite(z).all()
            or not np.isin(y, np.arange(4)).all() or len(np.unique(y)) < 2):
        raise ValueError('Need a finite, strict, aligned list')
    n = len(z)
    d = 1. / np.log2(2 + np.arange(n))
    d[10:] = 0.
    h, a = hinge(z, GAIN[y], d)
    linear, b = hinge(z, GAIN[y], np.arange(n, 0, -1, dtype=float))
    regret = 1. - one(z, y)[0]
    if h < regret - 1.e-10 or linear < -1.e-10:
        raise ValueError('Exposure bound failed')
    hi, lo = np.nonzero(y[:, None] > y)
    p = expit(z[lo] - z[hi]) / len(hi)
    human = np.bincount(lo, p, n) - np.bincount(hi, p, n)
    scale = np.linalg.norm(human)
    norms = np.linalg.norm([a, b], axis=1)
    active = bool(norms[0] > 1.e-14)
    if active:
        if min(norms) <= 1.e-14 or scale <= 0.:
            raise ValueError('Cannot match live gradients')
        directions = np.stack((a, b)) / norms[:, None]
        dist = float(np.linalg.norm(directions[0] - directions[1]))
        grads = (directions * scale).astype(np.float32)
        if not np.allclose(np.linalg.norm(grads.astype(float), axis=1), scale, atol=0., rtol=1.e-6):
            raise ValueError('Score norm mismatch')
    else:
        grads = np.zeros((2, n), np.float32)
        dist = 0.
    return grads, [int(active), dist, h, linear, regret, float(scale)]


def objective(z, y, arm):
    # Expose the raw diagnostic value, but apply only the matched update.
    grads, stats = signals(z.detach().cpu().double().numpy(), y)
    k = ARMS.index(arm)
    step = torch.as_tensor(grads[k], device=z.device, dtype=z.dtype)
    return z.new_tensor(stats[k + 2]) + (z - z.detach()) @ step, stats


def summarize(rows):
    x = np.asarray(rows, dtype=float)
    if x.shape != (199, 6) or not np.isfinite(x).all() or (x[:, 2] + 1.e-10 < x[:, 4]).any():
        raise ValueError('Incomplete or inconsistent screen')
    active = int(x[:, 0].sum())
    distinct = int((x[:, 1] > 1.e-6).sum())
    return dict(active=active, distinct=distinct, eligible=active >= 64 and distinct >= 64,
                head=float(x[:, 2].mean()), linear=float(x[:, 3].mean()),
                regret=float(x[:, 4].mean()), mean_distance=float(x[:, 1].mean()))
