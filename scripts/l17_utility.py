"""L1.7: local Gaussian exchange rates and ordered grade probabilities."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from l13_scores import D, SIZE

I, J = np.triu_indices(SIZE, 1)
LEVEL = np.array([.01, .1, 1.])
TAU = .126


@torch.no_grad()
def sensitivity(b, tau=TAU, nodes=12):
    """Tie density times conditional expected adjacent DCG discount drop."""
    i, j = [torch.as_tensor(v, device=b.device) for v in (I, J)]
    h, w = [torch.as_tensor(v, device=b.device, dtype=b.dtype)
            for v in np.polynomial.hermite.hermgauss(nodes)]
    drop = torch.as_tensor(D[:10] - D[1:11], device=b.device, dtype=b.dtype)
    other = torch.arange(SIZE, device=b.device)
    exclude = (other == i[:, None]) | (other == j[:, None])
    mid = (b[:, i] + b[:, j]) / 2
    t = mid[..., None] + h * (tau / math.sqrt(2))
    z = (b[:, None, None, :] - t[..., None]) * (math.sqrt(2) / tau)
    probs = torch.special.ndtr(z).masked_fill(exclude[:, None, :], 0.)
    # Once ten others outrank a tie it contributes zero, even on later steps.
    mass = t.new_zeros((*t.shape, 10))
    mass[..., 0] = 1.
    for p in probs.split(1, dim=-1):
        mass = mass * (1. - p) + F.pad(mass[..., :-1], (1, 0)) * p
    delta = ((mass * drop).sum(-1) * w).sum(-1) / math.sqrt(math.pi)
    gap = (b[:, i] - b[:, j]) / tau
    return delta * torch.exp(-.5 * gap.square()) / (tau * math.sqrt(2 * math.pi))


def incident(edge):
    mat = np.zeros((len(edge), SIZE, SIZE), dtype='d')
    mat[:, I, J] = edge
    return mat.sum(1) + mat.sum(2)


def normalize(weight):
    s = weight.sum(1, keepdims=True)
    return weight / np.where(s > 0., s, 1.)


def network(width):
    return nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 4))


def ordered(logits):
    # Two log-sum-exp groups per threshold avoid log(0) in the tails.
    return torch.stack([logits[..., k:].logsumexp(-1) - logits[..., :k].logsumexp(-1)
                        for k in range(1, 4)], dim=-1)


def expected(logits):
    return logits.softmax(-1) @ logits.new_tensor([0., .01, .1, 1.])


def point_loss(logits, y, ordinal):
    if not ordinal:
        return (expected(logits) - y).square()
    targets = (y[..., None] >= y.new_tensor(LEVEL)).to(y.dtype)
    return F.binary_cross_entropy_with_logits(
        ordered(logits), targets, reduction='none').mean(-1)


def center(x):
    return x - x.mean(-1, keepdims=True)


def projection(m, b):
    v = center(b)
    return float((center(m) * v).sum() / np.square(v).sum())
