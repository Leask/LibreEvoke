"""Estimate the value of resolving two senses of a shared atom."""

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit
import torch

from l1_encode import check
from l123_bias import balance
from l168_gate import contributions
from l169_side import query_terms

SEED = 18701
ARMS = ('learned', 'within', 'rotate', 'raw', 'scale')


def context(x, pos, owner, h, device):
    valid = pos >= 0
    mass = np.bincount(pos[valid], x.data[valid])
    total = np.bincount(owner, mass)
    check(len(mass) == len(h) and (mass > 0).all(), 'Peak mass')
    val = torch.tensor(h, device=device, dtype=torch.float32)
    val.div_(val.norm(dim=1, keepdim=True).clamp_min(1.e-8))
    return val, torch.as_tensor(owner, device=device, dtype=torch.long), val.new_tensor(mass / total[owner])


def center(val, owner, w):
    mean = val.new_zeros((int(owner.max()) + 1, val.shape[1]))
    for start in range(0, len(val), 16384):
        s = slice(start, start + 16384)
        mean.index_add_(0, owner[s], val[s] * w[s, None])
    out = torch.empty_like(val)
    for start in range(0, len(val), 16384):
        s = slice(start, start + 16384)
        a = val[s] - mean[owner[s]]
        size = a.norm(dim=1, keepdim=True)
        out[s] = torch.where(size > 1.e-6, a / size.clamp_min(1.e-6), 0.)
    return out


def signed(q, d, a, b):
    xy = (q[a] * d[b]).sum(1).clamp(-1., 1.)
    return 2. / np.pi * torch.asin(xy)


def signals(q, d, query, doc, keys, hit, device):
    row, a, impact = query_terms(q, query[0], keys, hit)
    _, b, rhs = contributions(d, doc[0], keys, hit)
    check(np.array_equal(impact, rhs), 'Intersection drift')
    keep = (a >= 0) & (b >= 0)
    rng = np.random.default_rng(SEED)
    owner = doc[1]
    ix = np.arange(len(owner))
    for g in np.split(ix, np.flatnonzero(np.diff(owner)) + 1):
        rng.shuffle(g)
    check(np.array_equal(owner[ix], owner), 'Permutation leak')
    alt = torch.as_tensor(ix, device=device)
    out = {}
    q0 = context(q, *query, device)
    d0 = context(d, *doc, device)

    def score(left, right, shuffle=False):
        values = []
        for start in range(0, len(a), 16384):
            s = slice(start, start + 16384)
            j = torch.as_tensor(b[s], device=device, dtype=torch.long)
            i = torch.as_tensor(a[s], device=device, dtype=torch.long)
            values.append(signed(left, right, i, alt[j] if shuffle else j))
        corr = torch.cat(values).cpu().numpy()
        corr[~keep] = 0.
        return np.bincount(row, impact * corr, minlength=len(keys))

    out['raw'] = score(q0[0], d0[0])
    u, v = center(*q0), center(*d0)
    del q0, d0
    out['learned'] = score(u, v)
    out['within'] = score(u, v, True)
    perm = torch.as_tensor(rng.permutation(u.shape[1]), device=device)
    out['rotate'] = score(u[:, perm], v)
    meta = dict(hits=len(row), missing=int((~keep).sum()), moved=int((ix != np.arange(len(ix))).sum()))
    return out, meta


def fit(base, sem, correction, db, held):
    rows = db['ordinary']
    i, j = rows[~held[rows[:, 0]]].T
    check(not held[j].any(), 'Training boundary')
    w = balance(db['group'][i])
    if correction is None:
        shift, norm, lower = sem, 1., -1.
    else:
        raw = sem + correction
        check(raw.min() >= -1.e-7, 'Negative mass')
        norm = raw[~held].sum() / sem[~held].sum()
        check(np.isfinite(norm) and norm > 0., 'Normalization')
        shift, lower = raw / norm - sem, 0.
    z = np.column_stack([base[i] - base[j], shift[i] - shift[j]])
    rms = np.sqrt(w @ np.square(z[:, 0]))
    check(np.isfinite(rms) and rms > 0., 'RMS')
    z /= rms

    def cost(v):
        diff = z @ v
        loss = w @ np.logaddexp(0., -diff) + .001 * v[1] ** 2
        return loss, -(w * expit(-diff)) @ z + np.array([0., .002 * v[1]])

    box = LinearConstraint([[-lower, 1.], [-1., 1.]], [0., -np.inf], [np.inf, 0.])
    start = np.array([1., 0.])
    result = minimize(cost, start, method='SLSQP', jac=True, constraints=[box],
                      bounds=[(.02, 4.), (None, None)], options=dict(ftol=1.e-11, maxiter=150))
    check(result.success and result.fun <= cost(start)[0] + 1.e-8, str(result.message))
    g, alpha = result.x
    frac = np.clip(alpha / g, lower, 1.)
    if abs(frac) < 1.e-8:
        frac = 0.
    return base + frac * shift, dict(norm=float(norm), coef=float(frac), gain=float(g),
                                    rms=float(rms), loss=float(result.fun))
