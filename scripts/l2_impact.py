"""Closed two-level isotonic targets and a differentiable, fixed-Q64 student."""

import math

import numpy as np
import torch

from l1_encode import check
from l2_partner import K, objective

ARMS = ('Compete', 'Sham', 'Repair')


def correction(z, valid):
    """Minimize squared change to a two-level order with a .1 logit gap."""
    check(z.ndim == 2 and z.shape == valid.shape and valid[:, :K].all()
          and valid[:, K:].any(1).all() and np.isfinite(z).all(), 'Invalid slate')
    bg = z[:, :K]
    pos = np.where(valid[:, K:], z[:, K:], np.inf)
    bottom = pos.min(1, keepdims=True)
    ceiling = bg.max(1, keepdims=True)
    wrong = bottom <= ceiling
    lo, hi = bottom - .1, ceiling
    for _ in range(60):
        level = .5 * (lo + hi)
        pressure = np.maximum(level + .1 - pos, 0.).sum(1, keepdims=True)
        pressure -= np.maximum(bg - level, 0.).sum(1, keepdims=True)
        lo = np.where(pressure < 0., level, lo)
        hi = np.where(pressure < 0., hi, level)
    delta = np.hstack([np.minimum(0., hi - bg), np.maximum(0., hi + .1 - pos)])
    delta = np.where(wrong, delta, 0.)
    check(np.abs(delta.sum(1)).max() < 1.e-9 and not delta[~valid].any(), 'Nonconserving target')
    target = z + delta
    gap = np.where(valid[:, K:], target[:, K:], np.inf).min(1) - target[:, :K].max(1)
    check((gap[wrong.ravel()] >= .1 - 1.e-10).all(), 'Unrepaired target')
    return delta


def sham(delta, ids, seed):
    result = delta.copy()
    for i, key in enumerate(ids):
        rng = np.random.default_rng([seed, int(key)])
        result[i, :K] = rng.permutation(delta[i, :K])
    return result


def features(data):
    keep = data['keep']
    rank = data['features'].gather(1, keep[:, :, None].expand(-1, -1, 4))
    token = data['token'].gather(1, keep)
    hidden = data['states'][token].float() * math.sqrt(768.)
    keys = torch.as_tensor(data['keys'], device=keep.device)
    return dict(x=torch.cat([hidden, rank], dim=2), base=data['base'].gather(1, keep),
                keys=keys.gather(1, keep), keep=keep)


def impacts(model, x, base):
    factor = model.net(x).squeeze(-1).tanh()
    raw = base * torch.exp(math.log(2.) * factor)
    scale = base.double().sum(1, keepdim=True) / raw.double().sum(1, keepdim=True)
    return raw * scale.float()


def gather(d, selected, keys):
    check(len(selected) == len(keys), 'Mismatched training lengths')
    result = np.empty((len(keys), keys.shape[1], selected.shape[1]), dtype=np.float32)
    for i, (rows, cols) in enumerate(zip(selected, keys, strict=True)):
        result[i] = d[rows][:, cols].toarray().T
    return result


def grade(arm, target, valid, student, frozen):
    if arm == 'Compete':
        return objective(student, torch.ones_like(student[:, 0]),
                         torch.ones_like(student[:, :K]), valid[:, K:])
    check(arm in ('Repair', 'Sham'), 'Arm')
    return error(student - frozen, target, valid)


def error(estimate, target, valid):
    return (((estimate - target).square() * valid).sum(1) / valid.sum(1)).mean()
