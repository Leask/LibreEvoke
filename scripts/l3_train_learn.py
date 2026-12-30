"""One fixed-support TRAIN arm. Only explicit inputs and its signs enter."""

from hashlib import sha256
import math
from typing import NamedTuple

import torch

from l3_anchor_loss import controls
from l3_supply import require


class Inputs(NamedTuple):
    states: torch.Tensor
    basis: torch.Tensor
    weights: torch.Tensor
    hits: torch.Tensor
    lexical: torch.Tensor


class Scale(NamedTuple):
    alpha: float
    temperature: float


def calibration(data):
    def rms(values):
        centered = values - values.mean(dim=1, keepdim=True)
        result = float(centered.square().mean().sqrt())
        require(math.isfinite(result) and result > 0., 'Collapsed score scale')
        return result

    semantic = rms((data.hits * data.weights[:, None, :]).sum(dim=-1))
    return Scale(semantic / rms(data.lexical), semantic)


def score(data, weight, scale):
    x, e, q, docs, lexical = data
    offset = ((x @ weight.T) * e).sum(-1)
    center = (offset * q).sum(-1, keepdim=True) / q.sum(-1, keepdim=True)
    move = q * (offset - center)
    new = q + move
    shift = move.square().sum(-1) / q.square().sum(-1)
    hybrid = (docs * new[:, None]).sum(-1) + scale.alpha * lexical
    return hybrid / scale.temperature, shift, new


def spectral_step(weight):
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    weight.copy_((u * s.clamp_max(.25)) @ vh)


def objective(data, signs, field, weight, scale, protect):
    logits, shift, _ = score(data, weight, scale)
    loss = getattr(controls(logits, signs), field)
    return (loss + (.5 if protect else 0.) * shift).mean()


def fit(data, signs, field, scale, seed, protect):
    n, _, width = data.states.shape
    require(n == 256 and field in ('coarse', 'blind', 'observed', 'matched')
            and type(protect) is bool and signs.shape == (n, 2), 'Study schedule')
    require(all(t.dtype == torch.double and t.device.type == 'cpu'
                and not t.requires_grad and t.isfinite().all() for t in data),
            'Fixed CPU inputs')
    weight = torch.zeros((width, width), dtype=torch.double, requires_grad=True)
    opt = torch.optim.Adam([weight], lr=.005, betas=(.9, .999), eps=1e-8, foreach=False)
    gen = torch.Generator().manual_seed(seed)
    order = sha256()
    trace = []
    for epoch in range(9):
        with torch.no_grad():
            value = float(objective(data, signs, field, weight, scale, protect))
            radius = float(torch.linalg.matrix_norm(weight, 2))
            require(math.isfinite(value) and radius <= .25 + 1e-12, 'Invalid fit')
            trace.append((value, radius))
        if epoch == 8:
            break
        indexes = torch.randperm(n, generator=gen)
        order.update(indexes.numpy().tobytes())
        for rows in indexes.split(32):
            batch = Inputs(*(x.index_select(0, rows) for x in data))
            opt.zero_grad(set_to_none=True)
            loss = objective(batch, signs[rows], field, weight, scale, protect)
            loss.backward()
            require(weight.grad.isfinite().all(), 'Invalid gradient')
            opt.step()
            with torch.no_grad():
                spectral_step(weight)
    require(float(opt.state[weight]['step']) == 64, 'Incomplete schedule')
    return weight.detach(), trace, order.hexdigest()
