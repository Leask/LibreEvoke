"""One complete, redacted five-document loss, one live encoder graph.

Research only. The encoder must be deterministic, stateless and return
the unpruned, already rounded vector. Replay differentiates the current
selected values, not membership, the optimizer or a reserve objective.
"""

from typing import NamedTuple

import torch

from l3_anchor_loss import Controls, controls
from l3_blind_inputs import View


class Posting(NamedTuple):
    keys: torch.Tensor
    values: torch.Tensor


class Result(NamedTuple):
    postings: tuple[Posting, ...]
    scores: torch.Tensor
    loss: torch.Tensor
    gradients: tuple[torch.Tensor, ...]


def cut(x, limit):
    if (x.ndim != 1 or x.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(x).all() or (x < 0).any()
            or type(limit) is not int or not 0 < limit <= x.numel()):
        raise ValueError('Expected valid rounded activations and budget')
    ids = torch.argsort(x.detach(), descending=True, stable=True)[:limit]
    ids = ids[x.detach()[ids] > 0].sort().values
    if not ids.numel():
        raise ValueError('Empty support')
    return Posting(ids, x.index_select(0, ids))


def dot(q, d):
    # Index only the compact document. Unmatched entries have zero VJP.
    at = torch.searchsorted(d.keys, q.keys).clamp_max(d.keys.numel() - 1)
    weights = torch.where(d.keys[at] == q.keys, d.values[at], 0.)
    return (weights.double() * q.values.double()).sum()


def replay(view, offsets, encode, params, field='observed', budgets=(64, 192)):
    """Return gradients, never touch .grad. Only one disclosed View crosses in.

    encode(role, payload) must keep batch geometry fixed. A replay mismatch
    is terminal for this step; do not apply a subset of the gradients.
    Fixed lexical offsets must be in displayed document order.
    """
    if (type(view) is not View or type(view.documents) is not tuple
            or len(view.documents) != 5 or type(view.directions) is not tuple
            or len(view.directions) != 2
            or any(type(s) is not int or s not in (-1, 0, 1) for s in view.directions)
            or field not in Controls._fields):
        raise ValueError('Invalid public view or arm')
    if (offsets.shape != (5,) or not offsets.is_floating_point()
            or offsets.requires_grad or not offsets.isfinite().all()):
        raise ValueError('Expected five detached lexical offsets')
    rows = (view.query, *view.documents)
    if any(type(x) is not bytes or not x for x in rows) or len(set(view.documents)) != 5:
        raise ValueError('Invalid or duplicate inputs')
    params = tuple(params)
    if (not torch.is_grad_enabled() or not params or len(set(params)) != len(params)
            or any(not p.requires_grad or not p.is_leaf for p in params)):
        raise ValueError('Expected unique trainable leaves')
    versions = tuple(p._version for p in params)
    sizes = (budgets[0],) + (budgets[1],) * 5

    def forward(i):
        x = encode('document' if i else 'query', rows[i])
        if x.device != offsets.device:
            raise ValueError('Device mismatch')
        return cut(x, sizes[i]), (x.numel(), x.dtype)

    with torch.no_grad():
        cached, specs = zip(*(forward(i) for i in range(6)))
        if len(set(specs)) != 1:
            raise ValueError('Incompatible vocabulary or precision')

    values = tuple(p.values.requires_grad_() for p in cached)
    scores = torch.stack([dot(cached[0], doc) for doc in cached[1:]]) + offsets.double()
    signs = torch.tensor([view.directions], device=scores.device)
    loss = getattr(controls(scores[None], signs), field)[0]
    adjoints = torch.autograd.grad(loss, values)
    gradients = tuple(torch.zeros_like(p) for p in params)
    for i, (ref, adj) in enumerate(zip(cached, adjoints, strict=True)):
        post, spec = forward(i)
        if (spec != specs[i] or not torch.equal(post.keys, ref.keys)
                or not torch.equal(post.values.detach(), ref.values)
                or not post.values.requires_grad):
            raise ValueError('Invalid replay')
        part = torch.autograd.grad(post.values, params, grad_outputs=adj)
        for dst, src in zip(gradients, part, strict=True):
            dst.add_(src)
        del post, part
    if (versions != tuple(p._version for p in params)
            or not all(g.isfinite().all() for g in gradients)):
        raise ValueError('Parameter drift or nonfinite gradient')
    frozen = tuple(Posting(p.keys, p.values.detach()) for p in cached)
    return Result(frozen, scores.detach(), loss.detach(), gradients)
