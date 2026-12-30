"""Learn six priorities from signed wins, never from private votes."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence

SEED = 128201
MIN_COS = .8
EPS = 1.e-10


def outcomes(signs):
    sides = signs.reshape(*signs.shape[:-1], -1, 2)
    w = (sides > 0).all(-1).sum(-1)
    loss = (sides < 0).all(-1).sum(-1)
    return np.stack([w, w - loss], axis=-1)


def weights(signs, native):
    rows = outcomes(signs)
    gain = (rows > outcomes(native)).all(-1)
    clear = (rows > rows[..., ::-1, :]).all(-1)
    return (gain & clear).astype(int), rows.sum(-1)


def fit(axes, weight):
    coeff = weight[..., 0] - weight[..., 1]
    vec = (axes * coeff[..., None]).reshape(-1, 6).sum(0)
    size = float(np.linalg.norm(vec))
    if size <= EPS:
        return np.zeros(6), 0.
    return vec / size, size / float(np.abs(coeff).sum())


def estimate(axes, signs, native):
    check(axes.shape[:2] == signs.shape[:2] and signs.shape[2:] == (2, native.size), 'Shape')
    check(np.isin(signs, [-1, 0, 1]).all(), 'Primary comparisons only')
    mask, linear = weights(signs, native)
    one, two = [fit(x, y)[0] for x, y in zip(axes, mask, strict=True)]
    main, length = fit(axes, mask)
    cosine = float(one @ two)
    counts = mask.sum((1, 2)).tolist()
    return main, fit(axes, linear)[0], dict(counts=counts, length=length, cosine=cosine,
                                           stable=bool(min(counts) and cosine >= MIN_COS and length > 0))


def learn(probes, axes, signs, prior, site):
    w, _, _, d = evidence(probes)
    y = probes['target']
    orientation = np.column_stack([y, -y]).reshape(-1)
    native = np.sign((w * d).sum(1)) * orientation
    perm = np.random.default_rng(SEED + site).permutation(len(y))
    flip = np.repeat(y[perm] * y, 2)
    check(np.isin(flip, [-1, 1]).all() and (flip < 0).any(), 'Shuffle')
    main, linear, info = estimate(axes, signs, native)
    alt, _, control = estimate(axes, signs * flip, native * flip)
    params = np.column_stack([main, prior[:, 1], linear, alt, prior[:, 4]])
    return params, dict(cap=info, null=control), perm.astype(np.int32)
