"""Spectral-ball adapters over token states for one sparse query pass."""

import numpy as np
import torch

from l2_depth_kd import checked

RADIUS = .25
ARMS = ('Human', 'Token', 'Wrong', 'Mean', 'Scramble')


def transform(z, token, basis, weights):
    """token may have one row per query (Mean) or one per retained key."""
    offset = ((token @ z.T) * basis).sum(-1)
    mean = (offset * weights).sum(-1, keepdim=True) / weights.sum(-1, keepdim=True)
    return offset - mean


def error(s, reference):
    centered = s - s.mean(1, keepdim=True)
    norm = centered.square().mean(1, keepdim=True).sqrt()
    return 1. - ((centered / norm) * reference).mean()


def objective(arm, inputs):
    token, basis, weights, pairs, importance, background, true, wrong = inputs
    checked(arm in ARMS, 'Arm')
    width = basis.shape[-1]

    def forward(z):
        shift = transform(z, token, basis, weights).unsqueeze(-1)
        margin = pairs[:, :, 0] + torch.bmm(pairs[:, :, 1:], shift).squeeze(-1)
        human = (torch.logaddexp(-margin, torch.zeros_like(margin)) * importance).sum()
        other = background[:, :, 0] + torch.bmm(background[:, :, 1:], shift).squeeze(-1)
        shape = error(other, true)
        aux = error(other, wrong) if arm == 'Wrong' else shape
        cost = human + z.square().sum() / (2. * width)
        if arm != 'Human':
            cost = cost + aux
        return cost, human, shape

    return forward


def vertex(gradient):
    u, _, v = np.linalg.svd(gradient.detach().cpu().numpy(), full_matrices=False)
    return torch.as_tensor(-RADIUS * (u @ v), dtype=gradient.dtype, device=gradient.device)


def descend(loss, init):
    """Full-batch Frank-Wolfe with a monotone, training-only line search."""
    z = torch.zeros_like(init)
    trace = []
    steps = 0
    for step in range(33):
        z.requires_grad_(True)
        cost, human, shape = loss(z)
        grad, = torch.autograd.grad(cost, z)
        z = z.detach()
        direction = vertex(grad) - z
        gap = float(-(direction * grad).sum())
        current = float(cost.detach())
        checked(gap >= -1.e-10 and np.isfinite(current), 'Invalid linear minimum')
        trace.append((current, float(human.detach()), float(shape.detach()), gap))
        if gap <= 1.e-9 or step == 32:
            break
        for trial in range(30):
            fraction = .5 ** trial
            proposal = z + fraction * direction
            if float(loss(proposal)[0]) <= current - 1.e-4 * fraction * gap:
                z = proposal
                steps += 1
                break
        else:
            raise ValueError('No descent')
    checked(len(trace) == steps + 1, 'Trace')
    return z, np.asarray(trace)


def guard(loss, z, human, baseline):
    def feasible(w):
        return float(loss(w)[1]) <= baseline

    checked(feasible(human), 'Human anchor')
    if feasible(z):
        return z, 1.
    low, high = 0., 1.
    for _ in range(48):
        mid = .5 * (low + high)
        if feasible(human + mid * (z - human)):
            low = mid
        else:
            high = mid
    out = human + low * (z - human)
    checked(feasible(out), 'Human boundary')
    return out, low


def solve(arm, inputs, human=None):
    loss = objective(arm, inputs)
    dim = inputs[1].shape[-1]
    z, path = descend(loss, inputs[0].new_zeros(dim, dim))
    fraction = 1.
    if arm != 'Human':
        z, fraction = guard(loss, z, human, path[0, 1])
    spectral = float(np.linalg.norm(z.cpu().numpy(), ord=2))
    checked(spectral <= RADIUS + 1.e-10, 'Spectral norm')
    final = np.asarray([float(m) for m in loss(z)])
    checked(np.isfinite(final).all() and final[1] <= path[0, 1] + 1.e-10, 'Finite guard')
    return z, path, dict(steps=len(path) - 1, gap=float(path[-1, 3]), retained=fraction, norm=spectral,
                         pre_human=float(path[-1, 1] - path[0, 1]), human=float(final[1] - path[0, 1]),
                         alignment=float(path[0, 2] - final[2]))
