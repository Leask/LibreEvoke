"""Independent full-graph oracle and accounting for offline fixtures."""

import time
from weakref import WeakSet

import numpy as np
import torch

from l3_anchor_loss import controls
from l3_slate_replay import Posting, Result


def direct(view, offsets, encode, params, field='observed', budgets=(64, 192)):
    postings, vectors = [], []
    for i, raw in enumerate((view.query, *view.documents)):
        x = encode('document' if i else 'query', raw)
        a = x.detach().cpu().numpy()
        rank = np.argsort(-a, kind='stable')[:budgets[int(i > 0)]]
        ids = torch.tensor(np.sort(rank[a[rank] > 0]), device=x.device)
        values = x[ids]
        postings.append(Posting(ids, values.detach()))
        vectors.append(torch.zeros_like(x).scatter(0, ids, values).double())
    scores = torch.stack(vectors[1:]) @ vectors[0] + offsets.double()
    signs = torch.tensor([view.directions], device=scores.device)
    loss = getattr(controls(scores[None], signs), field)[0]
    grads = torch.autograd.grad(loss, params)
    return Result(tuple(postings), scores.detach(), loss.detach(), grads)


def compare(a, b, tolerance):
    for left, right in zip(a.postings, b.postings, strict=True):
        if not all(torch.equal(x, y) for x, y in zip(left, right, strict=True)):
            raise ValueError('Different postings')
    torch.testing.assert_close(a.scores, b.scores, rtol=0, atol=1e-10)
    torch.testing.assert_close(a.loss, b.loss, rtol=0, atol=1e-10)
    ref, replayed = [torch.cat([g.double().flatten() for g in z.gradients]) for z in (a, b)]
    err = (ref - replayed).abs()
    rel = float(err.norm() / ref.norm().clamp_min(1e-12))
    if not (rel <= tolerance and err.max() <= tolerance):
        raise ValueError(f'Gradient mismatch: {rel=}, max={float(err.max())}')
    return dict(absolute=float(err.max()), relative=rel,
                score=float((a.scores - b.scores).abs().max()),
                loss=float((a.loss - b.loss).abs()),
                step=float((.001 * ref - .001 * replayed).abs().max()))


class Ticket:
    pass


def timed(fn, encode, view, offsets, params):
    """Count live calls saving tensors, not unique storage or allocator bytes."""
    live = WeakSet()
    volumes = []
    peak = calls = 0

    def tracked(role, payload):
        nonlocal peak, calls
        calls += 1
        if not torch.is_grad_enabled():
            return encode(role, payload)
        marker = Ticket()
        volumes.append(0)

        def pack(x):
            nonlocal peak
            live.add(marker)
            peak = max(peak, len(live))
            if x.is_floating_point():
                volumes[-1] += x.numel() * x.element_size()
            return marker, x.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda pair: pair[1]):
            return encode(role, payload)

    start = time.process_time()
    out = fn(view, offsets, tracked, params)
    cpu = time.process_time() - start
    if live or len(volumes) != 6 or min(volumes) <= 0:
        raise ValueError('Graph accounting')
    return out, dict(cpu=cpu, calls=calls, graphs=peak, ref_bytes=volumes)
