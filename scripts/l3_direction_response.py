"""Measure the direction-only part of the graded loss at actual logits."""

from typing import NamedTuple

import torch


class Response(NamedTuple):
    delta: torch.Tensor
    useful: torch.Tensor
    total: torch.Tensor
    fraction: torch.Tensor


def response(scores, grades):
    """Per-question F-S and L1 norms of its score gradient, without pair tensors.

    Both grades must be present in every row. This does not predict the
    magnitude or alignment of the encoder parameter update.
    """
    if (scores.ndim != 2 or scores.shape != grades.shape or not scores.numel()
            or grades.device != scores.device or grades.dtype != torch.long
            or not scores.is_floating_point() or not torch.isfinite(scores).all()
            or ((grades < -1) | (grades > 3)).any()):
        raise ValueError('Expected finite scores and aligned grade rows')
    zero, two, three = (grades == v for v in (0, 2, 3))
    if not (zero.any(1) & two.any(1) & three.any(1)).all():
        raise ValueError('Expected grades 0, 2 and 3')
    x = scores.double()
    # Only log ratios to the explicit zeros enter the contrast.
    origin = x.masked_fill(~zero, -torch.inf).amax(1, keepdim=True).detach()
    x = x - origin
    z = x.masked_fill(~zero, -torch.inf).logsumexp(1, keepdim=True)
    relative = (x - z).masked_fill(grades < 2, 0.)
    h = torch.logaddexp(relative, torch.zeros_like(relative))
    p = relative.sigmoid()

    def avg(v, mask):
        return v.masked_fill(~mask, 0.).sum(1) / mask.sum(1)

    a, b = two.sum(1), three.sum(1)
    r = 2. * a.double() * b / ((a + b) * (a + b - 1))
    u, v = avg(p, two), avg(p, three)
    delta = .5 * r * (avg(h, two) - avg(h, three))
    if not torch.isfinite(delta).all():
        raise ValueError('Direction contrast outside range')
    return Response(delta, .5 * r * (u + v), r * torch.maximum(u, v), r)
