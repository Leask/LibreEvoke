"""A small query-side encoder for the existing pruned posting format."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l2_metrics import delta

ARMS = ('Human', 'Robust', 'Alert', 'Shuffle', 'Scalar', 'Guard')
KEYS = ('known', 'ndcg', 'strict', 'rescue', 'damage')


def context(docs):
    """Index-local attributes only. No teacher, other queries or labels."""
    if not docs.has_canonical_format or not np.isfinite(docs.data).all() or (docs.data <= 0.).any():
        raise ValueError('Invalid document codes')
    df = docs.getnnz(axis=0)
    vals = docs.data.astype(float)
    sums = np.bincount(docs.indices, weights=vals, minlength=len(df))
    squares = np.bincount(docs.indices, weights=vals ** 2, minlength=len(df))
    concentration = np.divide(sums ** 2, df * squares, where=df > 0, out=np.ones_like(sums))
    return np.column_stack([np.log1p(df) / np.log1p(docs.shape[0]),
                            np.sqrt(np.clip(1. - concentration, 0., 1.))])


def basis(q, attrs):
    if (not q.has_canonical_format or (np.diff(q.indptr) > 64).any() or not np.isfinite(q.data).all()
            or (q.data <= 0.).any() or attrs.shape != (q.shape[1], 2)):
        raise ValueError('Invalid query features')
    rows = np.repeat(np.arange(q.shape[0]), np.diff(q.indptr))
    peaks = np.zeros(q.shape[0])
    np.maximum.at(peaks, rows, q.data)
    x = np.column_stack((q.data / peaks[rows], attrs[q.indices]))
    hats = np.maximum(0., 1. - np.abs(x[:, :, None] * 3. - np.arange(4)))
    phi = np.einsum('bi,bj,bk->bijk', *hats.transpose(1, 0, 2)).reshape(-1, 64)
    if not np.allclose(phi.sum(1), 1., atol=1.e-12, rtol=0.):
        raise ValueError('Lost partition of unity')
    return phi


def emit(q, phi, theta):
    values = np.asarray(theta, dtype=float)
    if values.shape not in ((1,), (64,)) or not np.all(np.abs(values) <= .5):
        raise ValueError('Query head out of box')
    new = q.copy()
    shift = phi @ np.broadcast_to(values, (64,))
    adjusted = np.maximum(2. ** -24, q.data * (1. + shift))
    new.data = adjusted.astype(np.float16).astype(np.float32)
    if not np.isfinite(new.data).all() or (new.data <= 0.).any():
        raise ValueError('Invalid query posting')
    return new


def warning_flags(margin, teacher, owners, seed=22901):
    if (margin.shape != teacher.shape or owners.shape != margin.shape
            or not np.isfinite([margin, teacher]).all()):
        raise ValueError('Margin mismatch')
    warning = (margin > 0.) & (teacher <= 0.)
    sham = warning.copy()
    rng = np.random.default_rng(seed)
    for k in np.unique(owners):
        win = np.flatnonzero((owners == k) & (margin > 0.))
        order = win[np.argsort(margin[win], kind='stable')]
        for block in np.array_split(order, 4):
            sham[block] = rng.permutation(warning[block])
    return warning, sham


def pairs(y, sizes):
    if len(y) != sizes.sum() or (sizes <= 0).any() or not np.isin(y, range(4)).all():
        raise ValueError('Invalid roster')
    index = []
    for k, (n, end) in enumerate(zip(sizes, sizes.cumsum(), strict=True)):
        a = end - n
        i, j = np.where(y[a:end, None] > y[a:end])
        index.append(np.column_stack([i + a, j + a, np.full_like(i, k)]))
    return np.vstack(index).T


def balanced(k, flags, n):
    counts = np.bincount(k, weights=flags, minlength=n)
    if not np.any(counts):
        raise ValueError('No eligible contrasts')
    return flags / np.maximum(counts[k], 1.) / np.count_nonzero(counts)


def robust_move(u):
    return u.sum(1) - u.amax(1).relu()


def problem(q, d, phi, lex, y, sizes, scale, target, device):
    if len(sizes) != q.shape[0] or len(y) != d.shape[0] or phi.shape != (q.nnz, 64):
        raise ValueError('Shape mismatch')
    i, j, k = pairs(y, sizes)
    terms = np.zeros((len(y), 64))
    features = np.zeros((len(sizes), 64, 64))
    for m, (length, end) in enumerate(zip(sizes, sizes.cumsum(), strict=True)):
        a, b = q.indptr[m:m + 2]
        features[m, :b - a] = phi[a:b]
        v = d[end - length:end, :][:, q.indices[a:b]].toarray().astype(float)
        terms[end - length:end, :b - a] = v * q.data[a:b] / scale
    z = lex + terms.sum(1)
    margin = z[i] - z[j]
    tau = np.median(np.abs(margin[margin != 0.]))
    if not np.isfinite(tau) or tau <= 0. or len(np.unique(k)) != len(sizes):
        raise ValueError('Degenerate training')
    warn, sham = warning_flags(margin, target[i] - target[j], k)
    baseline = np.asarray(q[np.repeat(np.arange(len(sizes)), sizes)].multiply(d).sum(1)).ravel()
    if not np.allclose(baseline / scale + lex, z, rtol=1.e-5, atol=2.e-6):
        raise ValueError('Lost margin term')

    def cast(a):
        return torch.as_tensor(a, device=device, dtype=torch.double)

    x = cast(features)
    t = cast((terms[i] - terms[j]) / tau)
    idx = torch.as_tensor(k, device=device)
    b = cast(margin / tau)
    w = cast(balanced(k, np.ones_like(warn), len(sizes)))
    trust = cast(balanced(k, warn, len(sizes)))
    placebo = cast(balanced(k, sham, len(sizes)))

    def loss(theta, arm):
        if arm not in ARMS:
            raise ValueError('Unknown objective')
        changes = t * (x @ theta.expand(64))[idx]
        u = changes.sum(1) if arm in ('Human', 'Alert') else robust_move(changes)
        risk = w @ softplus(-b - u)
        if arm in ('Human', 'Robust'):
            return risk
        weights = placebo if arm == 'Shuffle' else trust
        return risk + .5 * (weights @ torch.relu(-u).square())

    stats = dict(pairs=len(i), warnings=int(warn.sum()), changed=int((warn != sham).sum()),
                 queries=int(len(np.unique(k[warn]))), tau=float(tau))
    return loss, stats, (i, j, k, warn, sham, t)


def train(loss, arm, device):
    theta = torch.zeros(1 if arm == 'Scalar' else 64, device=device, dtype=torch.double, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=.03, foreach=False)
    trace, tail = [], []
    for step in range(96):
        opt.zero_grad(set_to_none=True)
        value = loss(theta, arm)
        value.backward()
        trace.append([value.item(), theta.grad.norm().item()])
        opt.step()
        with torch.no_grad():
            theta.clamp_(-.5, .5)
            if step >= 64:
                tail.append(theta.clone())
    avg = torch.stack(tail).mean(0).clamp(-.5, .5)
    final = loss(avg, arm).item()
    if not np.isfinite(trace).all() or not np.isfinite(final):
        raise ArithmeticError('Training divergence')
    return dict(theta=avg.cpu().tolist(), trace=trace, final=final)


def turnover(base, update, grade, sizes):
    i, j, k = pairs(grade, sizes)
    delta_hit = .5 * (np.sign(update[i] - update[j]) - np.sign(base[i] - base[j]))
    count = np.bincount(k, minlength=len(sizes))
    out = []
    for sign in (1., -1.):
        values = np.bincount(k, weights=(sign * delta_hit).clip(min=0.), minlength=len(count))
        out.append(np.divide(values, count, out=np.full(len(count), np.nan), where=count > 0))
    return out


def decide(rows, work, warnings):
    names = {'zero', 'Weight', *ARMS}
    if set(rows) != names or set(work) != names or set(warnings) != set(ARMS):
        raise ValueError('Incomplete controls')
    diffs = {}
    for arm, scores in rows.items():
        if arm == 'Guard':
            continue
        diffs[arm] = {}
        for key in KEYS:
            x, y = rows['Guard'][key], scores[key]
            if x.shape != y.shape or not np.array_equal(np.isnan(x), np.isnan(y)):
                raise ValueError('Different denominator')
            ok = ~np.isnan(x)
            diffs[arm][key] = delta(x[ok], y[ok])
    checks = dict(
        benefit=diffs['Weight']['ndcg']['mean'] >= .001 and diffs['Weight']['ndcg']['ci'][0] > 0.,
        distinct=all(v['ndcg']['mean'] > 0. for v in diffs.values()),
        retain=all(diffs[a][k]['mean'] >= -.002 for k in ('known', 'strict') for a in ('zero', 'Weight')),
        protect=warnings['Guard'] < warnings['Robust'],
        cost=all(work[a] == work['Weight'] for a in ARMS)
        and all(work['Weight'][k] < work['zero'][k] for k in ('count', 'mean', 'p95')))
    return dict(checks=checks, advance=all(checks.values()), effects=diffs)
