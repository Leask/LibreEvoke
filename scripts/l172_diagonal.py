"""Query-side sensitivities to the actual latent projection columns."""

from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from l1_encode import check, digest
from l19_context import SPEC

SEED = 17201
ARMS = ('learned', 'within', 'global', 'column', 'centered')


def dictionary():
    path = Path('../models') / SPEC['name'] / SPEC['revision'] / 'model.safetensors'
    check(digest(path) == SPEC['sha256'], 'SlideOn source')
    with safe_open(path, framework='pt') as f:
        check(not any(k.startswith('head.lift') for k in f.keys()), 'Nonlinear head')
        w = f.get_tensor('head.W_enc').T.float().contiguous()
        b = f.get_tensor('head.b_dec').float()
    check(w.shape == (32768, 768) and b.shape == (768,), 'Projection dimensions')
    return w, b


def permutation(pos, size, seed=SEED):
    check(pos.min() >= 0, 'Missing peak')
    rng = np.random.default_rng(seed)
    order = np.argsort(pos, kind='stable')
    other = order.copy()
    for g in np.split(other, 1 + np.flatnonzero(np.diff(pos[order]))):
        rng.shuffle(g)
    dest = np.empty_like(order)
    dest[order] = other
    check(np.array_equal(pos[dest], pos), 'Peak split')
    return dest, rng.permutation(size)


def inputs(h, b, w, ids, pos, maps, arm):
    check(arm in ARMS and len(pos) == len(ids) and min(pos) >= 0, 'Projection inputs')
    local, global_ids = maps
    if arm == 'global':
        ids = global_ids[ids]
    elif arm == 'within':
        ids = ids[local]
    if arm == 'column':
        return w[ids]
    x = h[pos] - b
    return x if arm == 'centered' else x * w[ids]


def normalize(x):
    norm = x.square().mean(1, keepdim=True).sqrt()
    check(torch.isfinite(norm).all().item() and norm.min().item() > 0., 'Invalid features')
    return x.div_(norm)
