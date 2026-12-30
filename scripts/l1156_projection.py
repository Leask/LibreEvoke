"""Separate realizability, rank compression and input covariance."""

import numpy as np
from scipy.linalg import solve

from l1_encode import check
from l1153_adapt import STEP
from l1155_finiteband import ARMS as PREVIOUS, NEW as CHANGES, screen as previous

NEW = (*CHANGES, 'raw')
ARMS = (*PREVIOUS, 'one', 'raw')


def limit(x, z, train):
    """RMS before radial truncation, with no held statistic."""
    radius = np.linalg.norm(x, axis=1)
    rms = float(np.sqrt(np.mean(radius[train] ** 2)))
    check(np.isfinite(rms) and rms > 0., 'No motion')
    delta = x * (STEP / np.maximum(rms, radius / 3.))[:, None]
    applied = np.linalg.norm(delta, axis=1)
    check(applied.max() <= 3. * STEP + 1.e-12, 'Radius cap')
    predicted = float((delta[train] * z[train]).sum())
    cosine = predicted / (np.linalg.norm(delta[train]) * np.linalg.norm(z[train]))
    stats = dict(rms=rms, actual=float(np.sqrt(np.mean(applied[train] ** 2))),
                 clipped=int((radius[train] > 3. * rms).sum()),
                 cosine=float(cosine), predicted=predicted)
    return delta, stats


def project(h, z, train, raw=False):
    check(not z[~train].any(), 'Held gradient')
    x = h.astype(float)
    mean = x[train].mean(0)
    x -= mean
    t = x[train]
    m = t.T @ z[train].astype(float)
    gram = t.T @ t
    penalty = float(gram.trace() / gram.shape[0])
    check(penalty > 0., 'Degenerate inputs')
    gram.flat[::len(gram) + 1] += penalty
    coef = solve(gram, m, assume_a='pos')
    residual = np.linalg.norm(gram @ coef - m) / np.linalg.norm(m)
    check(residual < 1.e-8, 'Ridge solve')
    y, stats = limit(x @ coef, z, train)
    stats.update(penalty=penalty, residual=float(residual), mean=mean.tolist())
    direct = limit(x @ m, z, train) if raw else None
    return y, stats, coef, direct


def screen(table, traffic):
    out = previous(table, traffic)
    t = table['dual']['arms']
    for name in ('one', 'raw'):
        out[name] = bool(np.all(np.array(t['update']) > np.array(t[name]) + 1.e-12))
    return out
