"""Fixed-scale projection of human, hybrid and cross-encoder margins."""

import numpy as np

from l1_encode import check
from l15_scale import rms

RIDGE = .01
GAP = .126


def center(x):
    return x - x.mean(1, keepdims=True)


def standard(x):
    return center(x) / np.maximum(x.std(1, keepdims=True), 1.e-6)


def moments(x, target, mask):
    """Mean pair-margin risk via within-query covariance, not sampled pairs."""
    n = mask.sum(1, keepdims=True)
    w = mask / np.maximum(n, 1) * (n >= 2)
    check(w.sum() > 0., 'Empty training support')
    x = x - np.einsum('ij,ijk->ik', w, x)[:, None, :]
    target = target - (w * target).sum(1, keepdims=True)
    w /= w.sum()
    unit = np.sqrt((w * target ** 2).sum())
    check(unit > 0., 'Constant target')
    a = (np.sqrt(w)[..., None] * x).reshape(-1, x.shape[-1])
    b = (np.sqrt(w) * target / unit).ravel()
    return a.T @ a, a.T @ b


def score(x, state):
    z = (center(x) / state['scale']).clip(-5., 5.)
    return center(z @ state['coef']) * state['factor']


def solve(x, y, mask, b, teacher, kind):
    scale = np.maximum(np.sqrt(np.mean(center(x) ** 2, axis=(0, 1))), .1)
    z = (center(x) / scale).clip(-5., 5.)
    all_rows = np.ones_like(mask)
    targets = dict(H=(y, mask), T=(standard(teacher), all_rows),
                   B=(standard(b), all_rows))
    covs = [moments(z, *targets[k]) for k in kind]
    a = np.mean([v[0] for v in covs], 0)
    c = np.mean([v[1] for v in covs], 0)
    coef = np.linalg.solve(a + RIDGE * np.eye(len(c)), c)
    width = rms(center(z @ coef))
    check(np.isfinite(width) and width > 1.e-8, 'No useful variation')
    state = dict(coef=coef, scale=scale, factor=GAP / width)
    loss = float(1. - 2 * (c @ coef) + coef @ a @ coef)
    return state, loss


def columns(data, spec):
    keys = dict(X='x', L='local', A='attributes', B='bullets', Q='q')
    return np.concatenate([data[keys[k]] for k in spec], axis=-1).astype('d')


def arms(catalog):
    for k, cols in [('X', 'X'), ('L', 'XL'), ('C', 'XLAB')]:
        if k != 'C' or catalog:
            for kind in ('H', 'T', 'HT', 'HB'):
                yield f'{k}-{kind}', cols, kind
            yield f'{k}Q-H', cols + 'Q', 'H'
    if catalog:
        yield 'LA-H', 'XLA', 'H'
        yield 'LB-H', 'XLB', 'H'
