"""Direct uniform-window rank optimization for single-index impacts."""

import numpy as np
from scipy.special import expit

from l1_encode import check
from l1296_atomscale import contrasts

HALF = .125
LIMIT = .5 - HALF


def accuracy(margin, w):
    return float(w @ (margin > 0.).mean(1))


def average(t, x, m, w):
    """Probability of strict success under a uniform coefficient."""
    z = m + t * x[:, None]
    width = 2. * HALF * abs(x[:, None])
    part = np.divide(z, width, out=np.zeros_like(z), where=width > 0.)
    return float(w @ np.where(width > 0., np.clip(.5 + part, 0., 1.), m > 0.).mean(1))


def window(x, m, w):
    base = accuracy(m, w)
    mask = x != 0.
    threshold = -m[mask] / x[mask, None]
    slope = np.sign(x[mask]) * w[mask] / (2. * HALF * m.shape[1])
    start = np.maximum(-LIMIT, threshold - HALF)
    end = np.minimum(LIMIT, threshold + HALF)
    live = end > start
    rates = np.broadcast_to(slope[:, None], live.shape)[live]
    times = np.r_[start[live], end[live], -LIMIT, 0., LIMIT]
    jumps = np.r_[rates, -rates, 0., 0., 0.]
    knots, inv = np.unique(times, return_inverse=True)
    slopes = np.cumsum(np.bincount(inv, weights=jumps))
    score = average(-LIMIT, x, m, w) + np.r_[0., np.cumsum(slopes[:-1] * np.diff(knots))]
    check(abs(slopes[-1]) < 1.e-10, 'Slope conservation')
    best = np.lexsort((knots, abs(knots), -score.round(12)))[0]
    t = float(knots[best])
    optimum = average(t, x, m, w)
    check(abs(optimum - score[best]) < 1.e-10, 'Window score')
    if round(optimum, 12) <= round(base, 12):
        t = 0.
    point = accuracy(m + t * x[:, None], w)
    return [t, optimum - base, point - base, len(knots)]


def pressure(x, semantic, margins, w, temp):
    """Separate score scaling from the orthogonal impact at t=0."""
    alpha = (w @ (x * semantic)) / (w @ (semantic * semantic))
    scale = alpha * semantic
    v = w * expit(-margins / temp).mean(1) / temp
    check(abs(w @ ((x - scale) * semantic)) < 1.e-10, 'Projection')
    return dict(alpha=float(alpha), total=float(v @ x), scale=float(v @ scale),
                residual=float(v @ (x - scale)))


def train(model):
    rows, offsets, _, _, temp, _, raw = model
    dx, m, w = contrasts(rows, raw, offsets)
    params = np.array([window(x, m, w) for x in dx.T])
    return params, pressure(dx[:, 0], dx[:, -1], m, w, temp)


def rounding(rows, offsets, raw, t, rounded):
    full = raw[:, -1] + t * raw[:, 0]
    scores = np.column_stack([raw[:, -1], full, rounded])
    flags, start = [], 0
    for n in rows['length']:
        y = rows['grade'][start:start + n]
        s = scores[start:start + n, None] + offsets[start:start + n, :, None]
        i, j = np.where(y[:, None] > y[None, :])
        start += n
        if len(i):
            flags.append(s[i] > s[j])
    check(start == len(rows['grade']), 'Length')
    values = np.array([z.mean((0, 1)) for z in flags])
    changes = np.diff(values.sum(0) / len(rows['length']))
    a, b, c = np.concatenate(flags).reshape(-1, 3).T
    return dict(continuous=float(changes[0]), rounding=float(changes[1]),
                changed=int((a != b).sum()), toggled=int((b != c).sum()),
                repaired=int((~b & c).sum()), lost=int((b & ~c).sum()))
