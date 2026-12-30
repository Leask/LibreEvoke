"""Learn separable response curves for existing positive FP16 activations."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from l1_encode import check
from l123_bias import balance


def stats(x, ids):
    sample = x[np.unique(ids)]
    check(sample.nnz > 0 and np.all(sample.data > 0), 'Empty training support')
    n = np.bincount(sample.indices, minlength=x.shape[1])
    total = np.bincount(sample.indices, sample.data, minlength=x.shape[1])
    mean = (total + 12. * sample.data.mean(dtype=float)) / (n + 12.)
    return n / sample.shape[0], mean


def hits(q, d, keys):
    rows, cols, left, right = [], [], [], []
    for start in range(0, len(keys), 1024):
        i, j = keys[start:start + 1024].T
        a, b = q[i], d[j]
        joint = a.multiply(b).tocoo()
        rows.append(joint.row + start)
        cols.append(joint.col)
        left.append(np.asarray(a[joint.row, joint.col]).ravel())
        right.append(np.asarray(b[joint.row, joint.col]).ravel())
    return tuple(np.concatenate(x) for x in (rows, cols, left, right))


def bucket(weight, mean):
    return (weight >= (2. / 3.) * mean).astype(int) + (weight >= 1.5 * mean)


def codes(hit, q, d, train):
    row, col, a, b = hit
    _, qm = stats(q, train[:, 0])
    df, dm = stats(d, train[:, 1])
    band = np.searchsorted([.02, .20], df[col], side='right')
    return band, bucket(a, qm[col]), bucket(b, dm[col])


def design(n, hit, code):
    row, _, a, b = hit
    band, left, right = code
    pos = row * 27 + band * 9 + left * 3 + right
    return np.bincount(pos, a.astype(float) * b, minlength=n * 27).reshape(n, 27)


def replay(n, hit, code, curves):
    row, _, a, b = hit
    band, left, right = code
    if curves.shape[1] == 1:
        band = np.zeros_like(band)
    qa = (a * curves[0, band, left]).astype('e').astype(float)
    db = (b * curves[1, band, right]).astype('e').astype(float)
    check(np.all((qa > 0) & (db > 0) & np.isfinite(qa * db)), 'FP16 support')
    return np.bincount(row, qa * db, minlength=n)


def targets(db, held, teacher, seed):
    rng = np.random.default_rng(seed)
    rows, mass, goals = [], [], []
    for name in ('ordinary', 'dual'):
        ix = db[name]
        ix = ix[~held[ix[:, 0]]]
        check(len(ix) > 0 and not held[ix].any(), 'Training boundary')
        a, b = ix[:, ::2].ravel(), ix[:, 1::2].ravel()
        prob = expit(teacher[a] - teacher[b])
        check(np.isfinite(prob).all(), 'Missing training teacher')
        rows.append(np.stack([a, b]))
        w = balance(db['group'][a])
        mass.append(.5 * w)
        goals.append(np.vstack([prob, rng.permutation(prob), np.full_like(prob, w @ prob)]))
    truth, shuffled, smooth = .5 + .5 * np.hstack(goals)
    target = dict(learned=truth, human=np.ones_like(truth), shuffled=shuffled,
                  smooth=smooth, shared=truth)
    return np.hstack(rows), np.concatenate(mass), target


def value_grad(params, x, lex, a, b, w, target, scale):
    log = params[1:].reshape(2, -1, 3)
    gain = params[0]
    curve = np.exp(log)
    coef = curve[0, :, :, None] * curve[1, :, None, :]
    score = (x @ coef.ravel() + lex) / scale
    margin = score[a] - score[b]
    z = gain * margin
    loss = w @ (np.logaddexp(0., z) - z * target) + .001 * np.square(log).mean()
    err = w * (expit(z) - target)
    adj = np.bincount(a, err, minlength=len(x)) - np.bincount(b, err, minlength=len(x))
    grad = (adj @ x).reshape(coef.shape) * coef * (gain / scale)
    slope = np.stack([grad.sum(2), grad.sum(1)]) + .002 * log / log.size
    return loss, np.r_[err @ margin, slope.ravel()]


def fit(x, lex, rows, w, target, shared=False):
    if shared:
        x = x.reshape(len(x), 3, 9).sum(1)
    a, b = rows
    base = x.sum(1) + lex
    scale = np.sqrt(w @ np.square(base[a] - base[b]))
    check(scale > 0. and np.isfinite(scale), 'Singular baseline')
    start = np.zeros(7 if shared else 19)
    start[0] = 1.
    args = (x, lex, a, b, w, target, scale)
    c = np.log(2.)
    result = minimize(value_grad, start, args=args, jac=True, method='L-BFGS-B',
                      bounds=[(.02, 4.)] + [(-c, c)] * (len(start) - 1),
                      options=dict(ftol=1.e-10, gtol=1.e-7, maxiter=250))
    initial = value_grad(start, *args)[0]
    check(result.success and result.fun <= initial + 1.e-8, str(result.message))
    curves = np.exp(result.x[1:].reshape(2, -1, 3))
    return curves, dict(gain=float(result.x[0]), scale=float(scale), steps=int(result.nit),
                        loss=[float(initial), float(result.fun)], curves=curves.tolist())


def encode(x, band, mean, side):
    check(side.shape in ((3, 3), (1, 3)), 'Curve dimensions')
    out = x.copy()
    for start in range(0, x.nnz, 250000):
        ix = slice(start, start + 250000)
        col, val = x.indices[ix], x.data[ix]
        r = band[col] if len(side) == 3 else 0
        coef = side[r, bucket(val, mean[col])]
        out.data[ix] = (val * coef).astype('e')
    check(np.isfinite(out.data).all() and np.all(out.data > 0.), 'Lost posting')
    return out
