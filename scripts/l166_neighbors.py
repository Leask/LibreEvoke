"""Use document-only neighborhood votes as semantic posting features."""

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit
import torch

from l1_encode import check
from l123_bias import balance
from l164_dyad import coupled

ARMS = ('learned', 'sparse', 'random', 'location', 'collapsed', 'paired')
K = 8


def panel_ids(family, train, seed, limit=8192):
    rng = np.random.default_rng(seed)
    pool = rng.permutation(np.unique(train))
    _, first = np.unique(family[pool], return_index=True)
    ids = rng.permutation(pool[first])[:limit]
    check(len(ids) > K and len(np.unique(family[ids])) == len(ids), 'Reference size')
    return ids


def bucket(n):
    return (n >= 1).astype(int) + (n >= 2) + (n >= 4)


def dot_features(d, dense, device):
    row = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
    i = torch.as_tensor(row, device=device)
    j = torch.as_tensor(d.indices.astype(np.int64), device=device)
    raw = torch.zeros(d.shape, device=device, dtype=torch.float32)
    raw[i, j] = torch.as_tensor(d.data, dtype=torch.float32, device=device)
    raw.div_(raw.norm(dim=1, keepdim=True).clamp_min(1.e-12))
    check(np.allclose(np.linalg.norm(dense, axis=1), 1., atol=1.e-6), 'Teacher rows')
    return raw, torch.as_tensor(dense, dtype=torch.float32, device=device), i, j


def neighbors(x, family, pool, random, seed):
    device = x.device
    gen = torch.Generator(device=device).manual_seed(seed)
    ids = torch.as_tensor(pool, device=device)
    group = torch.as_tensor(family.astype(np.int64), device=device)
    ref = x[ids].T.contiguous()
    chunks = []
    for a in range(0, len(x), 1024):
        y = x[a:a + 1024]
        score = (torch.rand((len(y), len(pool)), device=device, generator=gen)
                 if random else y @ ref)
        forbidden = group[a:a + len(y), None] == group[ids][None, :]
        score.masked_fill_(forbidden, -torch.inf)
        top = torch.argsort(score, dim=1, descending=True, stable=True)[:, :K]
        chunks.append(ids[top])
    nn = torch.cat(chunks)
    check(not (group[nn] == group[:, None]).any().item(), 'Self or sibling')
    return nn


def votes(raw, nn, row, col):
    check(nn.shape == (len(raw), K), 'Neighbor shape')
    out = torch.zeros_like(row, dtype=torch.uint8)
    for j in range(K):
        out += raw[nn[:, j][row], col] > 0.
    return out.cpu().numpy()


def train(z, db, matched, held, paired):
    ix = db['ordinary']
    i, j = ix[~held[ix[:, 0]]].T
    check(len(i) and not held[j].any(), 'Split preference')
    wt = balance(db['group'][i])
    score = z.sum(1)
    rms = np.sqrt(wt @ np.square(score[i] - score[j]))
    check(rms > 0. and np.isfinite(rms), 'Training scale')
    x = z / rms
    tasks = []
    if paired:
        for rows, ids in matched.values():
            use = ~held[rows[:, 0]]
            check(use.any() and not held[rows[use]].any(), 'Split pair')
            tasks.append((rows[use], balance(ids[use])))
    n = x.shape[1] - 1

    def cost(w):
        s = x @ w
        m = s[i] - s[j]
        u = wt * (.5 if paired else 1.)
        loss = u @ np.logaddexp(0., -m)
        deriv = -u * expit(-m)
        grad = np.bincount(i, deriv, len(s)) - np.bincount(j, deriv, len(s))
        for rows, mass in tasks:
            a, b = rows[:, ::2], rows[:, 1::2]
            value, slope = coupled(s[a] - s[b], False)
            loss += .25 * (mass @ value)
            g = (.25 * mass[:, None] * slope).ravel()
            grad += np.bincount(a.ravel(), g, len(s)) - np.bincount(b.ravel(), g, len(s))
        diff = w[1:] - w[0]
        reg = .002 * diff / n
        return loss + .001 * (diff @ diff) / n, grad @ x + np.r_[-reg.sum(), reg]

    bound = np.vstack([np.column_stack([np.full(n, -a), np.eye(n)]) for a in (.5, 1.5)])
    constraint = LinearConstraint(bound, np.repeat([0., -np.inf], n), np.repeat([np.inf, 0.], n))
    start = np.ones(n + 1)
    prior = cost(start)[0]
    # Scale both value and gradient; preserve the absolute loss tolerance.
    def scaled(w):
        value, grad = cost(w)
        return 100. * value, 100. * grad

    fit = minimize(scaled, start, jac=True, method='SLSQP', constraints=[constraint],
                   bounds=[(.02, 4.)] + [(None, None)] * n, options=dict(ftol=1.e-8, maxiter=1500))
    final = cost(fit.x)[0]
    check(fit.success and final <= prior + 1.e-9, str(fit.message))
    ratio = fit.x[1:] / fit.x[0]
    check(ratio.min() >= .5 - 1.e-6 and ratio.max() <= 1.5 + 1.e-6, 'Infeasible fit')
    return ratio.clip(.5, 1.5), [float(prior), float(final)]


def covered(dense, keys, judged):
    keep = np.unique(keys[judged, 1])
    check(np.allclose(np.linalg.norm(dense[keep], axis=1), 1., atol=1.e-6), 'Missing judged ID')
    lookup = np.full(len(dense), -1, int)
    lookup[keep] = np.arange(len(keep))
    check(not np.any(dense[lookup < 0]), 'Unexpected extra embedding')
    return keep, lookup
