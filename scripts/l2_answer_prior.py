"""Train bounded document impact multipliers from judged preferences."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from l1_encode import check

SEED = 26401
RIDGE = .001
TEMP = .10
HEADS = ('Relative', 'Length', 'Blind', 'Shuffle')


def center(x):
    mean = x.mean(0)
    rms = np.sqrt(((x - mean) ** 2).sum(1).mean())
    check(np.isfinite(rms) and rms > 0., 'Constant features')
    return mean, rms


def hinges(values, knots):
    return np.column_stack([values, np.maximum(0., values[:, None] - knots)])


def statistics(mean, lengths, take):
    """Fit the transform only on distinct retained supervised documents."""
    take = np.unique(take)
    loglen = np.log1p(lengths[take].astype(float))
    mu, sigma = center(loglen[:, None])
    z = (loglen - mu) / sigma
    knots = np.quantile(z, [.25, .5, .75])
    a, ar = center(hinges(z, knots))
    b, br = center(mean[take].astype(float))
    return dict(mu=mu, sigma=sigma, knots=knots, a=a, ar=ar, b=b, br=br)


def features(mean, lengths, stats):
    s = stats
    z = (np.log1p(lengths.astype(float)) - s['mu']) / s['sigma']
    size = (hinges(z, s['knots']) - s['a']) / s['ar']
    text = (mean.astype(float) - s['b']) / s['br']
    return np.column_stack([size, text])


def pairs(grades, score, owner, shuffle):
    check(grades.shape == score.shape == owner.shape and np.isfinite(score).all(), 'Lengths')
    check((np.diff(owner) >= 0).all() and (score >= 0).all(), 'Ordering')
    take, counts, strict = [], 0, 0
    for idx in np.split(np.arange(len(owner)), 1 + np.flatnonzero(np.diff(owner))):
        y = grades[idx]
        if shuffle:
            y = np.random.default_rng([SEED, int(owner[idx[0]])]).permutation(y)
        hi, lo = np.where(y[:, None] > y[None, :])
        strict += len(hi)
        good = (score[idx[hi]] > 0.) & (score[idx[lo]] > 0.)
        hi, lo = hi[good], lo[good]
        if not len(hi):
            continue
        weight = (y[hi] - y[lo]).astype(float)
        take.append((idx[hi], idx[lo], weight / weight.sum()))
        counts += 1
    check(counts > 0, 'No usable preferences')
    left, right, mass = (np.concatenate(col) for col in zip(*take, strict=True))
    return left, right, mass / counts, dict(questions=counts, strict=strict, excluded=strict - len(left))


def objective(w, x, offset, left, right, weight):
    z = x @ w + offset
    bad = z[right] - z[left]
    value = weight @ np.logaddexp(0., bad) + .5 * RIDGE * (w @ w)
    slope = weight * expit(bad)
    grad = np.bincount(right, weights=slope, minlength=len(x)) - np.bincount(left, weights=slope, minlength=len(x))
    return float(value), x.T @ grad + RIDGE * w


def fit(x, score, grades, owner, name):
    check(name in HEADS and np.isfinite(x).all(), 'Features')
    if name == 'Length':
        x = x[:, :4].copy()
    left, right, mass, info = pairs(grades, score, owner, name == 'Shuffle')
    offset = np.zeros(len(x))
    if name != 'Blind':
        offset = np.log(np.where(score > 0., score, 1.)) / TEMP
    args = x, offset, left, right, mass
    init = np.zeros(x.shape[1])
    start = objective(init, *args)[0]
    res = minimize(objective, init, args=args, method='L-BFGS-B', jac=True,
                   options=dict(maxiter=128, gtol=1.e-8, ftol=1.e-13))
    gradient = float(np.abs(res.jac).max())
    check(np.isfinite(res.fun) and res.fun <= start + 1.e-12 and gradient <= 1.e-5, 'Fit')
    info.update(initial=start, loss=float(res.fun), gradient=gradient, steps=int(res.nit),
                norm=float(np.linalg.norm(res.x)))
    return res.x, info


def multipliers(x, w):
    raw = x[:, :len(w)] @ w
    return np.exp(TEMP * np.clip(raw, -1., 1.)), int((np.abs(raw) >= 1.).sum())


def rescale(matrix, factors):
    check(len(factors) == matrix.shape[0] and np.isfinite(factors).all() and (factors > 0.).all(), 'Factors')
    check(np.isfinite(matrix.data).all() and (matrix.data > 0.).all() and matrix.format == 'csr', 'Input')
    result = matrix.copy()
    floor = float(np.nextafter(np.float16(0.), np.float16(1.)))
    count = 0
    for i in range(0, len(factors), 4096):
        j = min(i + 4096, len(factors))
        rows = np.repeat(factors[i:j], np.diff(matrix.indptr[i:j + 1]))
        select = slice(matrix.indptr[i], matrix.indptr[j])
        change = (rows * matrix.data[select]).astype('f2')
        count += int((change == 0).sum())
        result.data[select] = np.maximum(change, floor)
    check(np.isfinite(result.data).all() and (result.data > 0.).all(), 'Impact range')
    return result, count
