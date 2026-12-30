"""Separate the intercept before and after fitting a query adapter."""

import numpy as np
from scipy import sparse
import torch

from l1_encode import check
from l1147_cone import risk
from l1151_prehead import truncate
from l1153_adapt import BASE, NEW as CHANGES, STEP, inputs, project, screen as original, solve

EXTRA = ('prior', 'constant', 'complement')
NEW = (*CHANGES, *EXTRA)
ARMS = (*BASE, *NEW)


def centered(h, z, train, order=None):
    x = h.astype(float)
    mean = x[train].mean(0)
    step, info = solve(x - mean, z, train, order)
    info['mean'] = mean.tolist()
    info['fraction'] = fraction(step[train])
    return step, info


def fraction(x):
    return float(np.sum(x.mean(0) ** 2) / np.mean(np.sum(x ** 2, axis=1)))


def decompose(h, train, info):
    t = h.astype(float) @ np.asarray(info['u']) / info['rms']
    prior = (STEP * np.clip(t, -3., 3.))[:, None] * np.asarray(info['v'])
    common = np.broadcast_to(prior[train].mean(0), prior.shape)
    return dict(prior=prior, constant=common, complement=prior - common), fraction(prior[train])


@torch.no_grad()
def actual(model, data, q, shifts, device):
    out = {k: [] for k in shifts}
    for ix, sl, group in inputs(data, q.shape[0]):
        owner = torch.as_tensor(group, device=device)
        for name, step in shifts.items():
            shifted = (data['h'][sl] + step[sl]).astype('e')
            x = torch.tensor(shifted, device=device, dtype=torch.float32)
            y, _, _ = project(model, x, owner, len(ix))
            out[name].append(truncate(y))
    inv = np.argsort(data['order'])
    return {k: sparse.vstack(v, format='csr')[inv] for k, v in out.items()}


def calibration(base, current, terms, held, scale):
    left, right, _ = terms[0]
    ratio = float(np.sqrt(np.mean((current[left] - current[right]) ** 2)) / scale)
    check(np.isfinite(ratio) and ratio > 0., 'Scalar')
    out = dict(ratio=ratio)
    for name, subset in [('train', terms), ('held', held)]:
        zero = risk(base, subset, scale, False)[0]
        for mode, value in [('', current), ('scalar_', base * ratio), ('norm_', current / ratio)]:
            change = risk(value, subset, scale, False)[0] - zero
            out[mode + name] = change.tolist()
    return out


def screen(table, traffic):
    result = original(table, traffic)
    t = table['dual']['arms']
    for key in EXTRA:
        result[key] = bool(np.all(np.array(t['update']) > np.array(t[key]) + 1.e-12))
    return result
