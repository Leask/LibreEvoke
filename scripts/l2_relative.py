"""Odd (preference-sensitive) score gradient with its radial part removed."""

import numpy as np

from l2_metrics import delta

KEYS = ('raw', 'reverse', 'even', 'odd', 'relative', 'scramble')


def relative(z, y):
    if z.ndim != 1 or z.shape != y.shape or not np.isfinite(z).all():
        raise ValueError('Misaligned scores')
    i, j = np.nonzero(y[:, None] > y)
    if not len(i):
        raise ValueError('No preferences')
    u = (np.bincount(j, minlength=len(y)) - np.bincount(i, minlength=len(y))) / (2 * len(i))
    x = z.astype(float)
    x -= x.mean()
    if x @ x:
        u -= x * ((x @ u) / (x @ x))
    if np.linalg.norm(u) < 1.e-12:
        u.fill(0.)
    return u


def summary(data):
    if data.shape != (167, 2, len(KEYS)) or not np.isfinite(data).all() or np.max(abs(data)) > 1.000001:
        raise ValueError('Bad transfer panel')
    means = data.mean(0)
    target = KEYS.index('relative')
    values = data.mean(1)
    comparisons = {key: delta(values[:, target], values[:, KEYS.index(key)])
                   for key in ('scramble', 'raw')}
    comparisons['zero'] = delta(values[:, target], np.zeros(len(values)))
    checks = [v['ci'][0] > 0 for v in comparisons.values()]
    return dict(contrasts=comparisons, layers={k: means[:, j].tolist() for j, k in enumerate(KEYS)},
                eligible=bool(all(checks) and np.min(means[:, target]) > 0))
