"""Separate relevance, within-tier structure and direction on TRAIN slates."""

from typing import NamedTuple

import torch


class Terms(NamedTuple):
    coarse: torch.Tensor
    symmetric: torch.Tensor
    ordered: torch.Tensor


def terms(scores, grades):
    """Per-query losses for one padded batch; no reduction across queries.

    Scores are the final hybrid logits at the caller's fixed scale. Each
    query needs at least two useful items and one explicit grade zero.
    -1 (unjudged or padding) and 1 are outside this contrast. The caller
    must supply unique document identities, one full row per question.
    """
    if scores.ndim != 2 or scores.shape != grades.shape or not scores.numel():
        raise ValueError('Expected aligned, nonempty matrices')
    if not scores.is_floating_point() or grades.dtype != torch.long or grades.device != scores.device:
        raise ValueError('Expected logits and int64 grades on the same device')
    if not torch.isfinite(scores).all() or ((grades < -1) | (grades > 3)).any():
        raise ValueError('Invalid score or grade')
    useful, zero = grades >= 2, grades == 0
    n = useful.sum(dim=1)
    if (n < 2).any() or not zero.any(dim=1).all():
        raise ValueError('Missing useful pair or explicit zero')
    x = scores if scores.dtype == torch.float64 else scores.float()
    active = useful | zero
    x = x.masked_fill(~active, -torch.inf)
    x = (x - x.amax(dim=1, keepdim=True).detach()).masked_fill(~active, 0)
    z = x.masked_fill(~zero, -torch.inf).logsumexp(dim=1)
    i, j = torch.triu_indices(x.shape[1], x.shape[1], offset=1, device=x.device)
    valid = useful[:, i] & useful[:, j]
    a, b = x[:, i], x[:, j]
    v = z[:, None]

    # Select two useful items before every zero, marginalizing the
    # order among zeros. Center each choice on its own target.
    def ordered(first, second):
        other = torch.logaddexp(second - first, v - first)
        return torch.logaddexp(torch.zeros_like(other), other) + torch.logaddexp(
            torch.zeros_like(second), v - second
        )

    ab, ba = ordered(a, b), ordered(b, a)
    coarse = -torch.logaddexp(-ab, -ba)
    same = grades[:, i] == grades[:, j]
    directed = torch.where(grades[:, i] > grades[:, j], ab, ba)
    symmetric = torch.where(same, coarse, (ab + ba) / 2)
    directed = torch.where(same, coarse, directed)

    def average(loss):
        return loss.masked_fill(~valid, 0).sum(dim=1) / (n * (n - 1) // 2)

    result = Terms(average(coarse), average(symmetric), average(directed))
    if not torch.isfinite(torch.stack(result)).all():
        raise ValueError('Loss outside computation range')
    return result
