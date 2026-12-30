"""Corpus-side descriptors with no online document lookup."""

import numpy as np
import torch
from torch import nn

from l1_encode import check
from l2_partner import ViewHead

DIM = 64
SEED = 25801


def codes(d, width=DIM, seed=SEED):
    rng = np.random.default_rng(seed)
    # The signs are generated once, before any labels are used.
    signs = rng.integers(0, 2, size=(d.shape[0], width), dtype=np.int8).astype(float)
    signs *= 2.
    signs -= 1.
    signs -= signs.mean(0)
    v = d.T.tocsr().astype(float) @ signs
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    result = np.divide(v, norms, out=np.zeros_like(v), where=norms > 1.e-10)
    return result.astype(np.float16)


def derange(df, table, width=64):
    active = np.flatnonzero(np.any(table != 0., axis=1))
    keys = active[np.argsort(df[active], kind='stable')]
    perm = np.arange(len(df))
    rng = np.random.default_rng(SEED + 1)
    check(len(active) > 1, 'Not enough keys')
    for i in range(0, len(keys), width):
        if i > 0 and len(keys) - i == 1:
            break
        n = width + 1 if len(keys) - i == width + 1 else width
        group = keys[i:i + n]
        perm[group] = np.roll(group, int(rng.integers(1, len(group))))
    check(not (perm[active] == active).any() and len(np.unique(perm)) == len(df), 'Derangement')
    return perm


class Interact(nn.Module):
    def __init__(self):
        super().__init__()
        self.common = ViewHead().net
        self.proj = nn.Linear(772, DIM)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def net(self, features):
        x = features[..., :772]
        emb = features[..., 772:]
        return self.common(x) + (self.proj(x) * emb).sum(-1, keepdim=True)


def conditional(base, target, pred, owner):
    """KL of teacher vs prediction, split by winning token, averaged across FIT."""
    def probability(x):
        return x / x.sum(1, keepdims=True)

    def kl(x, y):
        ratio = np.divide(x, y, out=np.ones_like(x), where=x > 0.)
        return (x * np.log(ratio)).sum(1)

    def marginal(x):
        y = np.zeros((len(x), int(owner.max()) + 1))
        np.add.at(y, (np.arange(len(x))[:, None], owner), x)
        return y

    check(((owner > 0) == (base > 0)).all() and ((pred > 0) == (base > 0)).all(), 'Group support')
    p = probability(target.astype(float))
    q = probability(pred.astype(float))
    total = kl(p, q)
    between = kl(marginal(p), marginal(q))
    check((total - between >= -1.e-10).all(), 'KL chain')
    return dict(between=float(between.mean()), within=float((total - between).mean()))
