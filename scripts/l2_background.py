"""Exact gradients on fixed hybrid posting support, TRAIN diagnostic only."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from l1_encode import check

SEED = 24401


def csr(matrix, device, dtype=torch.float32):
    a = matrix.tocsr()
    check(a.has_canonical_format, 'Noncanonical matrix')
    return torch.sparse_csr_tensor(
        torch.as_tensor(a.indptr, device=device, dtype=torch.int32),
        torch.as_tensor(a.indices, device=device, dtype=torch.int32),
        torch.as_tensor(a.data, device=device, dtype=dtype), size=a.shape)


class Dot(torch.autograd.Function):
    """Store both CSR orientations to avoid building a matrix gradient."""

    @staticmethod
    def forward(ctx, weights, documents, transpose):
        ctx.save_for_backward(transpose)
        return torch.sparse.mm(documents, weights.T.contiguous()).T.contiguous()

    @staticmethod
    def backward(ctx, derivative):
        transpose, = ctx.saved_tensors
        return torch.sparse.mm(transpose, derivative.T.contiguous()).T.contiguous(), None, None


def pack_weights(cols, values, size):
    # All padded slots map to a discarded column; live slots are unique.
    out = values.new_zeros((len(values), size + 1))
    return out.scatter_add_(1, cols, values)[:, :size]


def adjust(z, base, semantic):
    original = base * semantic
    updated = original * (1. + .5 * torch.tanh(z))
    mass = original.sum(dim=1, keepdim=True)
    normalized = updated * (mass / updated.sum(dim=1, keepdim=True))
    return torch.where(semantic, normalized, base * torch.sigmoid(z))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(768, 16, bias=False)
        self.mlp = nn.Sequential(nn.Linear(31, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, stats, hidden, base, semantic):
        x = torch.cat([stats, self.proj(hidden)], dim=2)
        return adjust(self.mlp(x).squeeze(2), base, semantic)


def temperature(initial):
    top = initial.topk(100, dim=1).values
    return torch.maximum(.05 * top[:, 0], (top[:, 0] - top[:, -1]) / math.log(100))


def distribution(logits, keep):
    count = keep.sum(dim=1, keepdim=True)
    centered = logits - (logits * keep).sum(dim=1, keepdim=True) / count
    std = ((centered.square() * keep).sum(dim=1, keepdim=True) / count).sqrt()
    return (centered / std.clamp_min(1.e-4)).masked_fill(~keep, -torch.inf).softmax(dim=1)


def objective(scores, temp, gold, valid, frontier, mask, local=False, teacher=None):
    # The restricted partition function is a union, not a multiset.
    x = scores / temp[:, None]
    observed = (x.gather(1, gold) * valid).sum(dim=1) / valid.sum(dim=1)
    if local:
        use = torch.zeros_like(x, dtype=torch.int32)
        use.scatter_add_(1, gold, valid.int())
        use.scatter_add_(1, frontier, mask.int())
        logz = x.masked_fill(use == 0, -torch.inf).logsumexp(dim=1)
    else:
        logz = x.logsumexp(dim=1)
    loss = logz - observed
    if teacher is not None:
        logits = x.gather(1, frontier).masked_fill(~mask, -torch.inf)
        logp = F.log_softmax(logits, dim=1).masked_fill(~mask, 0.)
        loss = loss - (logp * distribution(teacher, mask)).sum(dim=1)
    return loss.mean()


def pad(rows):
    lengths = np.asarray(list(map(len, rows)))
    check(len(rows) and lengths.min() > 0, 'Empty row')
    mask = np.arange(lengths.max())[None, :] < lengths[:, None]
    ids = np.zeros_like(mask, dtype=np.int64)
    ids[mask] = np.concatenate(rows)
    return ids, mask


def shuffle_tokens(indices, active, semantic):
    rng = np.random.default_rng(SEED + 1)
    result = indices.copy()
    for row in range(len(active)):
        for flag in (False, True):
            where = active[row] & (semantic[row] == flag)
            result[row, where] = rng.permutation(indices[row, where])
    return result


def fold_z(stats, active, training):
    values = stats[training][active[training]]
    center = values.mean(0)
    scale = values.std(0, correction=0).clamp_min(1.e-4)
    return ((stats - center) / scale).clamp(-5., 5.), center, scale
