"""Fit positive impact tables on graded hybrid margins with fixed retrieval work."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from l2_metrics import GAIN, delta

ARMS = ('Mix', 'DF', 'Word', 'Atom', 'Sham', 'Joint')


def buckets(d, seed):
    if (not d.has_canonical_format or not np.isfinite(d.data).all()
            or np.min(d.data) <= 0 or d.shape[0] == 0):
        raise ValueError('Positive canonical postings required')
    n = d.shape[0]
    df = d.getnnz(axis=0).astype(np.int64)
    order = np.lexsort((d.data, d.indices))
    keys, vals = d.indices[order], d.data[order]
    different = (keys[1:] != keys[:-1]) | (vals[1:] != vals[:-1])
    start = np.r_[0, 1 + np.flatnonzero(different)]
    end = np.r_[start[1:], d.nnz]
    count = df[keys[start]]
    ptr = np.r_[0, df.cumsum()]
    column = ptr[keys[start]]
    ordinal = 3 * (start + end - 2 * column) // (2 * count)
    band = (100 * count >= n).astype(int) + (10 * count >= n)
    raw = np.repeat((3 * band + ordinal).astype(np.int8), end - start)
    perm = raw.copy()
    rng = np.random.default_rng(seed)
    for i in np.flatnonzero(df > 1):
        rng.shuffle(perm[ptr[i]:ptr[i + 1]])
    out = np.empty((2, d.nnz), dtype=np.int8)
    out[0, order] = raw
    out[1, order] = perm
    return out


def features(q, d, group, n):
    if d.shape[0] != n.sum() or len(n) != q.shape[0] or q.shape[1] != d.shape[1]:
        raise ValueError('Judgment dimensions')
    if group.shape != (d.nnz,) or group.min() < 0 or group.max() >= 9:
        raise ValueError('Invalid rank code')
    rows = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
    ids = np.repeat(np.arange(len(n)), n)[rows]
    weights = np.asarray(q[ids, d.indices]).ravel().astype(float) * d.data
    return np.bincount(9 * rows + group, weights, minlength=9 * d.shape[0]).reshape(-1, 9)


def pairs(y, sizes):
    if sizes.sum() != len(y) or not np.isin(y, np.arange(4)).all():
        raise ValueError('Bad human roster')
    win, lose, coeff = [], [], []
    for m, b in zip(sizes, sizes.cumsum(), strict=True):
        g = GAIN[y[b - m:b]]
        i, j = np.where(g[:, None] > g)
        if not len(i):
            raise ValueError('No training signal')
        weight = g[i] - g[j]
        win.append(i + b - m)
        lose.append(j + b - m)
        coeff.append(weight / weight.sum() / len(sizes))
    return np.concatenate(win), np.concatenate(lose), np.concatenate(coeff)


def mapping(arm):
    if arm not in ARMS:
        raise ValueError('Unknown contrast')
    rows = np.arange(18)
    if arm == 'Mix':
        rows //= 9
    elif arm == 'DF':
        rows //= 3
    elif arm == 'Word':
        rows[:9] //= 3
    elif arm == 'Atom':
        rows[9:] = 9 + (rows[9:] - 9) // 3
    ids = np.unique(rows, return_inverse=True)[1]
    return np.eye(ids.max() + 1)[ids]


def objective(theta, matrix, weights, expand):
    z = matrix @ theta
    diff = expand @ theta
    diff -= diff.mean()
    f = weights @ np.logaddexp(0., -z) + .002 * np.mean(diff ** 2)
    g = -(matrix.T @ (weights * expit(-z))) + .004 * (expand.T @ diff) / len(diff)
    return f, g


def train(arm, vals, pair):
    i, j, a = pair
    change = vals[i] - vals[j]
    scale = float(np.sqrt(a @ change.sum(1) ** 2))
    if not np.isfinite(scale) or scale < 1.e-12:
        raise ValueError('No baseline contrast')
    expand = mapping(arm)
    x = (change @ expand) / scale
    init = np.ones(x.shape[1])
    args = x, a, expand
    opt = minimize(objective, init, args=args, jac=True, method='L-BFGS-B',
                   bounds=[(.05, 4.)] * len(init),
                   options={'ftol': 1.e-14, 'gtol': 1.e-10, 'maxiter': 4000, 'maxls': 50})
    grad = opt.x - np.clip(opt.x - opt.jac, .05, 4.)
    residual = float(np.max(abs(grad)))
    if not opt.success or not np.isfinite(opt.fun) or residual > 1.e-6:
        raise ValueError(('Solver', opt.message, residual))
    full = expand @ opt.x
    factors = full / full[:9].mean()
    return dict(factors=factors.tolist(), scale=scale, start=float(objective(init, *args)[0]),
                loss=float(opt.fun), slopes=full.tolist(), steps=int(opt.nit), grad=residual)


def recode(x, bins, factors, half):
    out = x.copy()
    data = (out.data.astype(float) * factors[bins]).astype(np.float32)
    if half:
        data = np.maximum(data.astype(np.float16).astype(np.float32), 2. ** -24)
    if (data <= 0.).any() or not np.isfinite(data).all():
        raise ValueError('Lost posting')
    out.data = data
    return out


def assess(table, fit):
    required = {*ARMS, 'Weight', 'zero', 'WeMM'}
    if set(table) != required or set(fit) != required:
        raise ValueError('Omitted control')
    effects = {}
    for name in required - {'Joint'}:
        row = {}
        for k, x, y in zip(('known', 'ndcg', 'strict'), table['Joint'], table[name], strict=True):
            use = np.isfinite(x)
            if not np.array_equal(np.isfinite(y), use):
                raise ValueError('Missing paired observation')
            row[k] = delta(x[use], y[use])
        effects[name] = row
    gain = effects['Weight']['ndcg']
    checks = dict(
        fit=fit['Joint']['ndcg'] > fit['Weight']['ndcg'],
        transfer=gain['mean'] >= .001 and gain['ci'][0] > 0.,
        controls=min(row['ndcg']['mean'] for k, row in effects.items() if k != 'WeMM') > 0.,
        retain=min(effects[k][m]['mean'] for k in ('Weight', 'zero') for m in ('known', 'strict')) >= -.002)
    return dict(checks=checks, effects=effects, advance=all(checks.values()))
