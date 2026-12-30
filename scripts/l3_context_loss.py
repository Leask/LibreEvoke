"""Offline TRAIN diagnostic: separate endpoint exposure from pairing noise."""

from typing import NamedTuple

import torch


class Block(NamedTuple):
    all_pairs: torch.Tensor
    cells: torch.Tensor
    fixed_high: torch.Tensor
    fixed_low: torch.Tensor
    matching: torch.Tensor


def block(values):
    """Per-topic averages. Columns of each control are alternative draws."""
    if values.ndim != 3 or values.shape[1:] != (2, 2) or not values.shape[0]:
        raise ValueError('Expected [topics, 2, 2]')
    return Block(values.mean((1, 2)), values.flatten(1), values.mean(2), values.mean(1),
                 torch.stack([x.diagonal(dim1=1, dim2=2).mean(1)
                              for x in (values, values.flip(2))], dim=1))


def contexts(scores, families, grades):
    """First four logits only. The third pair must not be in the graph.

    The caller supplies verified family IDs and grades in order H,H,L,L,H,L
    and excludes other queries in the component. The last H,L are reserved
    for diagnosis only. Human order is never replaced by teacher preferences.
    """
    if (scores.ndim != 2 or scores.shape[1] != 4 or not scores.shape[0]
            or not scores.is_floating_point() or not scores.isfinite().all()):
        raise ValueError('Expected four finite training scores per topic')
    if (families.shape != (scores.shape[0], 6) or grades.shape != families.shape
            or families.dtype != torch.long or grades.dtype != torch.long
            or (families < 0).any() or (families.sort(dim=1).values.diff(dim=1) == 0).any()
            or (grades != grades.new_tensor([3, 3, 2, 2, 3, 2])).any()):
        raise ValueError('Expected three disjoint 3>2 contexts per topic')
    x = scores.double()
    gaps = x[:, None, 2:] - x[:, :2, None]
    if not gaps.isfinite().all():
        raise ValueError('Pair difference outside range')
    zero = torch.zeros_like(gaps)
    forward = torch.logaddexp(zero, gaps)
    reverse = torch.logaddexp(zero, -gaps)
    # This term is a contrast, not a standalone loss for optimization.
    return block(forward), block(.5 * forward + .5 * reverse), block(.5 * gaps)
