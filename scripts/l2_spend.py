"""Budget-constrained shared semantic support, with no candidate features."""

import numpy as np
import torch

from l2_metrics import delta

ARMS = ('Joint', 'Copy', 'Sham', 'Split')
Q, D = .8, .75


def features(q, d):
    if q.shape[1] != d.shape[1] or not q.has_canonical_format or not d.has_canonical_format:
        raise ValueError('Misaligned sparse axis')
    df = d.getnnz(axis=0).astype(np.int64)
    sq = np.bincount(d.indices, weights=d.data.astype(float) ** 2, minlength=len(df))
    return df, np.column_stack((np.log1p(df), .5 * np.log(np.where(df, sq, 1.) / np.maximum(df, 1))))


def inclusion(priority, price, share):
    """Offset is differentiated implicitly, not through the bisection branches."""
    if not 0 < share < 1 or priority.ndim != 2 or price.shape != priority.shape:
        raise ValueError('Bad budget')
    with torch.no_grad():
        valid = price > 0
        v = torch.where(valid, priority, 0.)
        lo = v.min(1, keepdim=True).values - 12.
        hi = v.max(1, keepdim=True).values + 12.
        cap = share * price.sum(1, keepdim=True)
        for _ in range(36):
            cut = (lo + hi) * .5
            high = (price * torch.sigmoid(4. * (v - cut))).sum(1, keepdim=True) > cap
            lo, hi = torch.where(high, cut, lo), torch.where(high, hi, cut)
        p = torch.sigmoid(4. * (v - cut))
        grad = price * p * (1. - p)
        grad = grad / grad.sum(1, keepdim=True).clamp_min(1.e-20)
    offset = cut + ((priority - priority.detach()) * grad).sum(1, keepdim=True)
    return torch.sigmoid(4. * (priority - offset)) * valid


def moments(r, p, t, u, v, split=False):
    x, y = p * u, t * v
    base = x - y
    conditional = p * (1. - p) * u.square() + t * (1. - t) * v.square()
    outer = x.square() + y.square() if split else base.square()
    return r * base, r * (conditional + (1. - r) * outer)


def packed(matrix, df, side, device):
    n = np.diff(matrix.indptr)
    i = np.repeat(np.arange(len(n)), n)
    j = np.arange(matrix.nnz) - matrix.indptr[i]
    values = np.zeros((len(n), n.max()), dtype=float)
    cost = np.zeros_like(values)
    ids = np.full(values.shape, -1, dtype=np.int64)
    if np.any(n == 0) or np.any(matrix.data <= 0.) or not np.isfinite(matrix.data).all():
        raise ValueError('Invalid source')
    ids[i, j], values[i, j] = matrix.indices, np.log(matrix.data.astype(float))
    cost[i, j] = df[matrix.indices] if side == Q else 1.
    if not (cost.sum(1) > 0.).all():
        raise ValueError('No observed terms')
    return ids, torch.as_tensor(values, device=device), torch.as_tensor(cost, device=device)


def problem(q, d, grade, sizes, lex, scale, device):
    if len(sizes) != q.shape[0] or sizes.sum() != len(grade) or len(grade) != d.shape[0]:
        raise ValueError('List size')
    df, x = features(q, d)
    qi, qw, qc = packed(q, df, Q, device)
    di, dw, dc = packed(d, df, D, device)
    # Only document slots that occur in the query can affect a judged edge.
    ii, jj, owners, weights, slots = [], [], [], [], []
    for k, (b, n) in enumerate(zip(sizes.cumsum(), sizes, strict=True)):
        a = b - n
        i, j = np.nonzero(grade[a:b, None] > grade[a:b])
        if not len(i):
            raise ValueError('No strict edges')
        ii.extend(i + a)
        jj.extend(j + a)
        owners.extend([k] * len(i))
        weights.extend([1. / (len(i) * len(sizes))] * len(i))
        for row in range(a, b):
            lookup = {c: row * di.shape[1] + l for l, c in enumerate(di[row]) if c >= 0}
            slots.append([lookup.get(c, -1) for c in qi[k]])
    slots = np.asarray(slots)
    val = np.exp(qw.cpu().numpy()[np.repeat(np.arange(len(qi)), sizes)] +
                 dw.cpu().numpy().ravel()[slots]) / scale
    val[slots < 0] = 0.

    def tensor(a):
        return torch.as_tensor(np.asarray(a), device=device)

    i, j, k = map(tensor, (ii, jj, owners))
    index = tensor(slots.clip(min=0))
    a, b = index[i], index[j]
    u, v = tensor(val)[i], tensor(val)[j]
    base = tensor(np.asarray(lex, dtype=float)[ii] - np.asarray(lex, dtype=float)[jj])
    original = base + (u - v).sum(1)
    sign = tensor(np.random.default_rng(22401).choice([-1., 1.], len(ii)))
    w = tensor(weights)
    qx, dx = tensor(x[qi]), tensor(x[di])

    def loss(theta, arm):
        if arm not in ARMS:
            raise ValueError('Unknown objective')
        target = original.clamp_min(0.)
        if arm == 'Copy':
            target = original
        if arm == 'Sham':
            target = sign * (sign * original).clamp_min(0.)
        r = inclusion(qw + qx @ theta[0], qc, Q)
        z = inclusion(dw + dx @ theta[1], dc, D).flatten()
        # Absent document terms have zero contribution, including variance.
        mu, var = moments(r[k], z[a], z[b], u, v, arm == 'Split')
        return ((var.sum(1) + (base + mu.sum(1) - target).square()) * w).sum()

    return loss, len(ii)


def train(loss, arm, device):
    theta = torch.zeros((2, 2), device=device, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=.05, foreach=False)
    trace = []
    for _ in range(32):
        opt.zero_grad(set_to_none=True)
        val = loss(theta, arm)
        val.backward()
        opt.step()
        with torch.no_grad():
            theta.clamp_(-1., 1.)
            trace.append(val.item())
    with torch.no_grad():
        trace.append(loss(theta, arm).item())
    if not np.isfinite(trace).all():
        raise ValueError('Nonfinite training')
    return dict(theta=theta.detach().cpu().tolist(), trace=trace)


def select(matrix, df, x, theta, share):
    out = matrix.copy()
    out.data.fill(0.)
    priority = np.log(matrix.data.astype(float)) + (x @ np.asarray(theta))[matrix.indices]
    for a, b in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
        ids = matrix.indices[a:b]
        order = np.lexsort((ids, -priority[a:b]))
        if share == D:
            chosen = order[:max(1, int(len(ids) * share))]
        elif share == Q:
            remaining = int(df[ids].sum() * share)
            chosen = []
            for j in order:
                price = df[ids[j]]
                if 0 < price <= remaining:
                    chosen.append(j)
                    remaining -= price
        else:
            raise ValueError('Unsupported role')
        pos = np.asarray(chosen, dtype=int) + a
        out.data[pos] = matrix.data[pos]
    out.eliminate_zeros()
    return out


def decide(rows, work):
    diffs = {}
    for arm, rec in rows.items():
        if arm == 'Joint':
            continue
        diffs[arm] = {}
        for key, x in rec.items():
            valid = np.isfinite(x)
            if not np.array_equal(valid, np.isfinite(rows['Joint'][key])):
                raise ValueError('Coverage')
            diffs[arm][key] = delta(rows['Joint'][key][valid], x[valid])
    main, zero = work['Joint'], work['zero']
    z = diffs['zero']
    checks = dict(gain=min(diffs[k]['ndcg']['mean'] for k in ('Copy', 'Sham', 'Weight')) >= .001,
                  identifiable=diffs['Copy']['ndcg']['ci'][0] > 0. and diffs['Split']['ndcg']['mean'] > 0.,
                  rank=z['ndcg']['mean'] >= 0. and z['ndcg']['ci'][0] >= -.002,
                  retain=min(z[k]['mean'] for k in ('strict', 'known_e_100')) >= -.002,
                  cost=main['count'] <= .9 * zero['count'] and not main['empty'] and
                  max(main[k] / zero[k] for k in ('mean', 'p95')) <= .85)
    return dict(effects=diffs, checks=checks, advance=all(checks.values()))
