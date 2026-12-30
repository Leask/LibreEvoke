"""Learn one-sided predictions of support in competing exposures."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from l1_encode import check
from l156_response import stats
from l187_kernel import context
from l188_corners import classes

SEED = 18901
ARMS = ('learned', 'base', 'shuffle', 'column', 'constant')


def targets(rect, row, col, n):
    order = np.argsort(row, kind='stable')
    ptr = np.r_[0, np.bincount(row, minlength=n).cumsum()]
    tally = np.zeros((len(row), 4), dtype=np.int64)
    for start in range(0, len(rect), 512):
        ix = rect[start:start + 512].ravel()
        sizes = np.diff(ptr)[ix]
        cell = np.repeat(np.arange(len(ix)), sizes)
        at = ptr[ix[cell]] + np.arange(len(cell)) - (sizes.cumsum() - sizes)[cell]
        ind = order[at]
        pair = cell // 4
        key = (pair.astype(np.int64) << 32) + col[ind]
        _, rev = np.unique(key, return_inverse=True)
        shape = classes(np.bincount(rev, 1 << (cell % 4)).astype(int))[rev]
        np.add.at(tally, (ind, shape), 1)
    one, r, c, _ = tally.T
    count = tally.sum(1)
    valid = count > 0
    values = np.c_[one + r, one + c, one][valid] / count[valid, None]
    return valid, count[valid], values


def geometry(matrix, ids, cols, state, head, seed):
    pos, owner, h = state
    dev = head.device
    val, group, w = context(matrix, pos, owner, h, dev)
    avg = val.new_zeros((matrix.shape[0], val.shape[1]))
    for i in range(0, len(val), 16384):
        s = slice(i, i + 16384)
        avg.index_add_(0, group[s], val[s] * w[s, None])
    index = matrix.copy()
    index.data = np.arange(1, matrix.nnz + 1, dtype=np.int32)
    slot = np.asarray(index[ids, cols]).ravel() - 1
    check((slot >= 0).all(), 'Missing slot')
    rng = np.random.default_rng(seed)
    changed = np.arange(matrix.nnz)
    for start, stop in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
        rng.shuffle(changed[start:stop])
    check(np.array_equal(np.searchsorted(matrix.indptr, changed[slot], side='right') - 1, ids),
          'Text permutation')
    perm = rng.permutation(matrix.shape[1])
    result = {}
    for arm in ('learned', 'shuffle', 'column'):
        take = changed[slot] if arm == 'shuffle' else slot
        token = pos[take]
        label = matrix.indices[take]
        label = perm[label] if arm == 'column' else label
        parts = []
        for i in range(0, len(take), 16384):
            s = slice(i, i + 16384)
            t = torch.as_tensor(token[s], device=dev, dtype=torch.long)
            j = torch.as_tensor(label[s], device=dev, dtype=torch.long)
            a = val[t] - avg[group[t]]
            r = a.norm(dim=1)
            cos = (a * head[j]).sum(1) / r.clamp_min(1.e-6)
            v = torch.stack([torch.where(r > 1.e-6, cos, 0.), r, w[t]], dim=1)
            v[t < 0] = 0.
            parts.append(v)
        result[arm] = torch.cat(parts).cpu().numpy()
    return result


def covariates(matrix, train_ids, source, cols, impact):
    freq, mean = stats(matrix, train_ids)
    total = np.add.reduceat(matrix.data.astype(float), matrix.indptr[:-1])
    return np.log(np.c_[freq[cols] + 1. / len(np.unique(train_ids)), impact,
                        impact / mean[cols], impact / total[source]])


def weights(groups, mass):
    _, ix = np.unique(groups, return_inverse=True)
    v = mass / np.bincount(ix, mass)[ix]
    check((v > 0.).all(), 'Positive weights')
    return v / v.sum()


def regress(x, target, mass, train):
    w, y = mass, target[train]
    check(len(w) == len(y) and np.isclose(w.sum(), 1.), 'Weights')
    if x is None:
        mean = float(w @ y)
        return np.full(len(target), mean), dict(mean=mean)
    u = x[train]
    loc = w @ u
    scale = np.sqrt(w @ np.square(u - loc)).clip(min=1.e-7)
    z = (u - loc) / scale

    def loss(theta):
        pred = z @ theta[:-1] + theta[-1]
        risk = w @ (np.logaddexp(0., pred) - y * pred)
        grad = w * (expit(pred) - y)
        return (risk + .001 * np.square(theta[:-1]).sum(),
                np.r_[grad @ z + .002 * theta[:-1], grad.sum()])

    res = minimize(loss, np.zeros(z.shape[1] + 1), jac=True, method='L-BFGS-B',
                   options=dict(ftol=1.e-11, gtol=1.e-7, maxiter=150))
    check(res.success and np.isfinite(res.fun), str(res.message))
    v = expit(((x - loc) / scale) @ res.x[:-1] + res.x[-1])
    return v, dict(coef=res.x.tolist(), location=loc.tolist(), scale=scale.tolist())


def evaluate(y, p, mass, group):
    check((y >= 0.).all() and (y <= 1.).all() and np.isfinite(p).all(), 'Target')
    v = np.clip(p, 1.e-12, 1. - 1.e-12)
    loss = -y * np.log(v) - (1. - y) * np.log1p(-v)
    brier = y * (1. - v) ** 2 + (1. - y) * v ** 2
    table = np.column_stack([loss, brier, y, v])
    return dict(pooled=(mass / mass.sum() @ table).tolist(),
                component=(weights(group, mass) @ table).tolist())
