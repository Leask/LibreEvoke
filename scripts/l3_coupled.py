"""Training research only: exact expectation over one coupled key swap."""

from itertools import product

import torch
from torch.nn.functional import softplus


def coupled(weights, offsets, *, query=(64, 128), document=(192, 512)):
    """Three rows: query, preferred document and lower-graded document.

    Direct loss differentiates the hard compact scores. Auxiliary deltas
    differentiate selection probabilities ONLY; each column is a separate
    hypothetical intervention, not a choice of index for a given query.
    """
    if (weights.ndim != 2 or weights.shape[0] != 3
            or not weights.is_floating_point() or not weights.isfinite().all()
            or (weights < 0).any()):
        raise ValueError('expected three nonnegative finite pooled rows')
    for keep, wide in (query, document):
        if not 0 < keep < wide <= weights.size(1):
            raise ValueError('invalid compact or reserve budget')
    x = weights.double()
    bias = torch.as_tensor(offsets, device=x.device, dtype=x.dtype).detach()
    if bias.shape != (2,) or not bias.isfinite().all():
        raise ValueError('expected two finite lexical offsets')

    k, h = query
    n, m = document
    order = torch.argsort(x.detach(), descending=True, stable=True)
    qi, di = order[0, :k], order[1:, :n]
    q = torch.zeros_like(x[0]).scatter(0, qi, x[0, qi])
    d = torch.zeros_like(x[1:]).scatter(1, di, x[1:].gather(1, di))
    scores = d @ q + bias
    direct = softplus(scores[1] - scores[0], threshold=50)

    keys = order[0, k:h]
    reserve = torch.zeros_like(d, dtype=torch.bool)
    reserve.scatter_(1, order[1:, n:m], True)
    eligible = reserve[:, keys] & (x[1:, keys] > 0)
    eligible &= (x[0, keys] > 0) & (d[:, keys] == 0).all(dim=0)
    allowed = torch.cat((eligible.any(dim=0, keepdim=True), eligible))
    u, v = qi[-1], di[:, -1]
    a, b = q[u], d.gather(1, v[:, None]).squeeze(1)
    donor = torch.cat((a.view(1), b))
    r = x[:, keys]
    denom = torch.where(allowed, r + donor[:, None], 1.)
    probability = torch.where(allowed, r / denom, 0.).T

    # Shared query switch; each document has its own reserve membership.
    states = x.new_tensor(list(product((0, 1), repeat=3)))[:, None, :]
    mass = torch.where(states.bool(), probability, 1 - probability).prod(-1)
    with torch.no_grad():
        switches = states * allowed.T
        left, right = switches[:, :, :1], switches[:, :, 1:]
        dq = a * (d[:, keys].T - d[:, u])
        dd = b * (q[keys, None] - q[v])
        # Donors that coincide contribute a second mixed term.
        cross = left * right * a * b * (1 + (u == v).long())
        base = scores.expand(len(states), len(keys), 2)
        only_q, only_d = left * dq, right * dd
        additive = base + only_q + only_d
        alternatives = {
            'query': base + only_q,
            'documents': base + only_d,
            'additive': additive,
            'joint': additive + cross,
        }

    deltas = {}
    for name, pair in alternatives.items():
        gap = pair[..., 1] - pair[..., 0]
        # Scalar and vector softplus can differ by one ULP at equal inputs.
        change = softplus(gap, threshold=50) - direct.detach()
        change = change.masked_fill(gap == (scores[1] - scores[0]).detach(), 0.)
        deltas[name] = (change * mass).sum(0)
    return {
        'compact': torch.vstack((q, d)),
        'scores': scores,
        'direct': direct,
        'keys': keys,
        'allowed': allowed.T,
        'probability': probability,
        'states': states[:, 0].bool(),
        'mass': mass,
        'alternatives': alternatives,
        'delta': deltas,
    }


@torch.no_grad()
def verify_gradient(rows, out, donors, pooled, upstream):
    """Independently reconstruct dL/drows from dL/dp for every coordinate."""
    expected = torch.zeros_like(rows, dtype=torch.float64)
    keys = out['keys']
    for side, donor in enumerate(donors):
        valid = out['allowed'][:, side]
        ids = keys[valid]
        r = rows[side, ids].double()
        c = rows[side, donor].double()
        scale = upstream[valid, side] / (r + c).square()
        expected[side, ids] = scale * c
        expected[side, donor] = -(scale * r).sum()
    torch.testing.assert_close(pooled, expected.to(pooled.dtype), rtol=1e-5, atol=1e-14)
    # A document donor can also occur among *inactive* query proposals.
    raw = pooled[:, keys].T
    active = out['allowed']
    collisions = keys[:, None] == torch.as_tensor(donors, device=keys.device)
    if raw[~(active | collisions)].any() or (active & collisions).any():
        raise ValueError('unexpected off-reserve derivative')
    return raw.masked_fill(~active, 0.), int(raw[~active].count_nonzero())
