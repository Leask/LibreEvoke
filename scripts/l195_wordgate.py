"""Context-in-place residuals for existing positive lexical postings."""

import numpy as np
import torch

from l1_encode import check
from l168_gate import features

SEED = 19501
ARMS = ('learned', 'shuffle', 'sameword', 'prior', 'full')


def setup(x, count, h, device):
    valid = count > 0
    check(len(count) == x.nnz == len(h), 'Slot inventory')
    pos = np.full(x.nnz, -1, int)
    pos[valid] = np.arange(valid.sum())
    slot_owner = np.repeat(np.arange(x.shape[0]), np.diff(x.indptr))
    owners = slot_owner[valid]
    design = features(x, pos, owners, h[valid], device)
    return pos, owners, design


def cross_word(cols, held):
    """Random cycles within each training word, leaving singletons intact."""
    idx = np.flatnonzero(~held)
    if not len(idx):
        return np.arange(len(cols))
    rng = np.random.default_rng(SEED)
    order = idx[np.lexsort((rng.random(len(idx)), cols[idx]))]
    start = np.r_[0, 1 + np.flatnonzero(np.diff(cols[order]))]
    end = np.r_[start[1:], len(order)]
    perm = np.arange(len(cols))
    perm[order] = np.roll(order, -1)
    perm[order[end - 1]] = order[start]
    check(np.array_equal(cols, cols[perm]) and np.all(perm[held] == np.flatnonzero(held)),
          'Context leak')
    return perm


def fold_input(design, values, valid, owners, perm=None):
    h, low, item, _, same, n = design
    mass = values[valid].astype(float)
    total = np.bincount(owners, mass)
    w = torch.as_tensor(mass / total[owners], device=h.device, dtype=h.dtype)
    if perm is not None:
        same = torch.as_tensor(perm, device=h.device, dtype=torch.long)
    return h, low, item, w, same, n


def encode(values, pos, shift, owner, centered):
    movement = shift.detach().cpu().numpy().astype(float)
    check(movement[-1] == 0. and np.max(np.abs(movement)) <= .500001, 'Shift range')
    out = (values.astype(float) * (1. + movement[pos])).astype('f')
    check(np.isfinite(out).all() and (out > 0.).all(), 'Lexical support')
    check(np.array_equal(values[pos < 0], out[pos < 0]), 'Unmapped edit')
    base = np.bincount(owner, values)
    error = np.bincount(owner, out.astype(float) - values)
    maximum = float(np.max(np.abs(error) / np.maximum(base, 1.e-12)))
    if centered:
        check(maximum < 1.e-5, 'Conservation')
    return out, maximum
