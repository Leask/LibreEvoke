"""Gradients of Gaussian-smoothed slate utility at adjacent-swap boundaries."""

import numpy as np

from l2_boundaries import D, SLOPE, boundaries
from l2_metrics import GAIN, delta, evaluate

ARMS = ('Alone', 'Sham', 'Wins', 'Joint')
CONTROL = ('Weight', 'zero', 'Human', 'Depth', 'WeMM')


def covariance(features, tau2, row, arm):
    """Match the mean variance of score differences, not item variances."""
    n = len(features)
    if (arm not in ARMS or n < 2 or features.ndim != 2 or not 0 < tau2 < np.inf
            or not np.isfinite(features).all()):
        raise ValueError('Invalid posting noise')
    centered = features.astype(float) - features.mean(axis=0, dtype=float)
    gram = centered @ centered.T
    if arm == 'Alone' or gram.trace() == 0:
        return tau2 * np.eye(n)
    if arm == 'Sham':
        ids = np.random.default_rng(24602 + row).permutation(n)
        gram = gram[np.ix_(ids, ids)]
    return tau2 * (.95 * (n - 1.) / gram.trace() * gram + .05 * np.eye(n))


def gradient(scores, labels, cov, normal, *, wins=False):
    """Differentiate the expected metric; conditional draws integrate the other titles."""
    n = len(scores)
    if (labels.shape != (n,) or scores.shape != (n,) or cov.shape != (n, n)
            or normal.ndim != 2 or normal.shape[1] != n or not len(normal)
            or not np.isfinite(scores).all() or not np.isfinite(normal).all()
            or not np.isfinite(cov).all() or not np.allclose(cov, cov.T)
            or not np.isin(labels, np.arange(4)).all()):
        raise ValueError('Invalid list')
    i, j = np.nonzero(labels[:, None] > labels)
    if not len(i):
        return np.zeros(n)
    pos = np.arange(len(i))
    u = cov[i] - cov[j]
    var = u[pos, i] - u[pos, j]
    gap = scores[i] - scores[j]
    density = np.exp(-.5 * gap ** 2 / var) / np.sqrt(2. * np.pi * var)
    if wins:
        flux = density / len(i)
    else:
        gains = GAIN[labels]
        ideal = D[:n] @ np.sort(gains)[::-1][:10]
        z = normal @ np.linalg.cholesky(cov).T + scores
        # Project a draw onto each pair's tie using the conditional Gaussian law.
        step = (z[:, i] - z[:, j]).T / var[:, None]
        adjusted = z[None, :, :] - u[:, None, :] * step[:, :, None]
        higher = adjusted > adjusted[pos, :, i, None]
        higher[pos, :, i] = False
        higher[pos, :, j] = False
        rank = higher.sum(axis=2)
        drop = np.r_[SLOPE, 0.][rank.clip(max=10)].mean(1)
        flux = (gains[i] - gains[j]) * density * drop / ideal
    return np.bincount(i, flux, n) - np.bincount(j, flux, n)


def direction(scores, labels, cov, arm, row):
    z = np.random.default_rng(23601 + row).standard_normal((32, len(scores)))
    return gradient(scores, labels, cov, np.vstack((z, -z)), wins=arm == 'Wins')


def accounting(before, after, grades, sizes):
    diff = boundaries(after, grades, sizes) - boundaries(before, grades, sizes)
    change = evaluate(after, grades, sizes)[:, 0] - evaluate(before, grades, sizes)[:, 0]
    if not np.allclose(change, diff.sum(1), atol=1.e-12, rtol=0.):
        raise ValueError('Non-conserving change')
    positive = np.maximum(diff, 0.)
    harm = np.maximum(-diff, 0.)
    return dict(gain=float(positive.sum(1).mean()), harm=float(harm.sum(1).mean()),
                added=positive.mean(0).tolist(), lost=harm.mean(0).tolist())


def decide(fit, table, impact, work, empty):
    if set(table) != {*CONTROL, *ARMS} or set(fit) != set(table):
        raise ValueError('Missing arm')
    effects = {}
    for name, row in table.items():
        if name == 'Joint':
            continue
        effects[name] = {}
        for key, x, y in zip(('known', 'ndcg', 'strict'), table['Joint'], row, strict=True):
            ok = np.isfinite(x)
            if not np.array_equal(ok, np.isfinite(y)) or np.isinf(x).any() or np.isinf(y).any():
                raise ValueError('Invalid metric or denominator')
            effects[name][key] = delta(x[ok], y[ok])
    w, s = work['Weight'], work['Joint']
    gain = effects['Weight']['ndcg']
    checks = dict(
        fit=fit['Joint']['ndcg'] >= fit['Weight']['ndcg'] + .002 and fit['Joint']['ndcg'] > fit['Wins']['ndcg'],
        transfer=gain['mean'] >= .001 and gain['ci'][0] > 0.,
        controls=min(v['ndcg']['mean'] for k, v in effects.items() if k != 'WeMM') > 0.,
        protection=impact['Joint']['harm'] <= impact['Human']['harm'] + .001,
        retain=min(effects[k][m]['mean'] for k in ('Weight', 'zero') for m in ('known', 'strict')) >= -.002,
        cost=s['count'] == w['count'] and empty['Joint'] == 0
        and all(s[m] <= 1.02 * w[m] for m in ('mean', 'p95')))
    return dict(checks=checks, effects=effects, advance=all(checks.values()))
