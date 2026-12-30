"""L2.2 paired token-pooling operator; no serving path or optimizer."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Support:
    token_ids: Tensor
    posting_ids: Tensor
    active: Tensor
    vocabulary: int
    owners: Tensor


def _posting_ids(pooled: Tensor, budget: int) -> Tensor:
    # Match L1 cut: rounded weight descending, then smaller atom ID.
    return torch.argsort(pooled, descending=True, stable=True)[:, :budget]


def pool(logits: Tensor, owners: Tensor, gate: Tensor, *, rows: int,
         token_k: int, budget: int, fixed: Support | None = None):
    """One batch of valid token logits (mask/punctuation already removed).

    Retain PyTorch's token-level topk convention; choose final postings after
    FP16 rounding like L2.0. An anchored atom that would vanish gets the
    smallest positive FP16 weight. Report this censoring, never hide it.
    """
    if logits.ndim != 2 or not logits.is_floating_point():
        raise ValueError('Expected real matrix of token activations')
    count, width = logits.shape
    if (rows < 1 or gate.shape != (width,) or owners.shape != (count,)
            or owners.dtype != torch.long or not 0 < token_k <= width
            or not 0 < budget <= width or count < rows):
        raise ValueError('Invalid shape, owners or sparsity')
    if not torch.equal(torch.unique(owners), torch.arange(rows, device=owners.device)):
        raise ValueError('Every row must own a valid token')
    if fixed is None:
        values, ids = logits.topk(token_k, dim=1)
    else:
        if (fixed.vocabulary != width or fixed.token_ids.shape != (count, token_k)
                or fixed.posting_ids.shape != (rows, budget)
                or not torch.equal(fixed.owners, owners)):
            raise ValueError('Reference and student must use identical token layout')
        ids = fixed.token_ids
        values = logits.gather(1, ids)
    indices = owners[:, None] * width + ids
    flat = logits.new_zeros(rows * width, dtype=torch.float32)
    maximum = flat.scatter_reduce(0, indices.flatten(), values.float().relu().flatten(),
                                  reduce='amax', include_self=True)
    pooled = (maximum.view(rows, width) * gate.float().relu()).half().float()
    if not torch.isfinite(pooled).all():
        raise ValueError('Nonfinite pooled weight')
    if fixed is None:
        posting_ids = _posting_ids(pooled.detach(), budget)
        active = pooled.gather(1, posting_ids).detach() > 0
        fixed = Support(ids.detach(), posting_ids, active, width, owners.detach().clone())
    weights = pooled.gather(1, fixed.posting_ids)
    censored = fixed.active & (weights == 0)
    kept = torch.where(fixed.active, weights.clamp_min(2. ** -24), 0.)
    result = torch.zeros_like(pooled).scatter(1, fixed.posting_ids, kept)
    return result, fixed, censored.sum()
