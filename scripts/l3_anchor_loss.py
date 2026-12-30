"""Offline controls for the number of revealed human directions, not retrieval."""

from typing import NamedTuple

import torch

from l3_order_signal import terms


class Controls(NamedTuple):
    coarse: torch.Tensor
    blind: torch.Tensor
    observed: torch.Tensor
    matched: torch.Tensor


def controls(scores, directions):
    """Two unordered 3/2 pairs in columns 0:2 and 2:4, one explicit 0 in 4.

    Independently randomize endpoint order before revealing labels. +1
    means the first endpoint wins, -1 the second, 0 undisclosed. Persist
    this mask per topic across all updates; never pass the diagnostic pair.
    """
    if (scores.ndim != 2 or scores.shape[1] != 5 or not scores.shape[0]
            or not scores.is_floating_point() or not scores.isfinite().all()):
        raise ValueError('Expected five finite logits')
    n = len(scores)
    if (directions.shape != (n, 2) or directions.device != scores.device
            or directions.dtype != torch.long or (directions < -1).any() or (directions > 1).any()):
        raise ValueError('Expected two signs or unknowns')

    # Enumerate four completions with the same logits and common zero.
    signs = directions.new_tensor([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    first = 2 + (signs == 1).long()
    pairs = torch.stack((first, 5 - first), dim=-1).reshape(4, 4)
    grades = torch.cat((pairs, pairs.new_zeros(4, 1)), dim=1)
    cells = terms(scores.repeat_interleave(4, dim=0), grades.repeat(n, 1))
    grid = cells.ordered.reshape(n, 4)
    blind = grid.mean(dim=1)
    visible = directions[:, None, :] != 0
    agrees = directions[:, None, :] == signs
    valid = (agrees | ~visible).all(dim=2)
    observed = grid.masked_fill(~valid, 0.).sum(dim=1) / valid.sum(dim=1)

    # A convex mixture of single-disclosure losses keeps total direction
    # weight fixed and cancels the two-bit grade-partition interaction.
    weights = (agrees & visible).sum(dim=2).to(grid.dtype)
    mixed = (grid * (weights / weights.sum(1, keepdim=True).clamp_min(1))).sum(1)
    matched = torch.where(directions.ne(0).any(dim=1), mixed, blind)
    return Controls(cells.coarse.reshape(n, 4)[:, 0], blind, observed, matched)
