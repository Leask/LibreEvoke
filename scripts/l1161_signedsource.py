"""Continuous source direction versus realized discrete utility."""

import numpy as np
from scipy.special import expit

from l1_encode import check

SEED = 116101
DRAWS = 511
ARMS = ('signed', 'shrink', 'combined')


def sides(terms):
    pairs = np.concatenate([np.column_stack((i.ravel(), j.ravel())) for i, j, _ in terms])
    pairs = np.unique(pairs, axis=0)
    check(len(np.unique(np.sort(pairs, axis=1), axis=0)) == len(pairs), 'Conflicting sides')
    return pairs


def margins(owner, base, changed, pairs, n):
    left, right = pairs.T
    check(np.array_equal(owner[left], owner[right]), 'Different queries')
    m = base[left] - base[right]
    scale = float(np.sqrt(np.mean(m ** 2)))
    check(scale > 0. and changed.shape[1] == 64, 'Scale or band')
    total = np.bincount(owner[left], minlength=n)
    far = np.zeros(n, dtype=int)
    result = np.zeros((2, 2, n, 64))
    for start in range(0, len(left), 4096):
        sl = slice(start, start + 4096)
        q = owner[left[sl]]
        after = changed[left[sl]] - changed[right[sl]]
        prior = m[sl, None]
        unchanged = (np.sign(after) == np.sign(prior)).all(1)
        far += np.bincount(q[unchanged], minlength=n)
        d = (after - prior) / scale
        for k, factor in enumerate((.5, expit(-prior / scale) - .5)):
            z = d * factor
            np.add.at(result[0, k], q, z)
            np.add.at(result[1, k], q[unchanged], z[unchanged])
    result /= np.maximum(total, 1)[None, None, :, None]
    check(np.isfinite(result).all(), 'Nonfinite training action')
    info = dict(n=len(left), far=int(far.sum()), scale=scale, queries=int((total > 0).sum()))
    return result.reshape(2, 2, n, 8, 8), info


def role(x, side):
    y = x.mean(axis=3 if side == 0 else 2)
    y -= y.mean(axis=2, keepdims=True)
    norm = np.linalg.norm(y, axis=2).sum(0)[None, :, None]
    return np.divide(y, norm, out=np.zeros_like(y), where=norm > 1.e-13)


def concordance(source, target, links, graph, seed):
    ids, group, size = np.unique(links, return_inverse=True, return_counts=True)
    mass = np.column_stack([np.full(len(links), 1. / len(links)), 1. / (len(ids) * size[group])])
    y, b = source
    parts = np.column_stack([y.ravel(), b.ravel(), (y + b).ravel()])
    weighted = (mass[:, None, :] * target[:, :, None]).reshape(-1, 2)
    actual = (graph @ parts).T @ weighted
    contributions = y.ravel()[:, None] * (graph.T @ weighted)
    direct = np.zeros((len(ids), 2))
    np.add.at(direct, group, contributions.reshape(len(links), -1, 2).sum(1))
    check(np.allclose(actual[0], direct.sum(0), atol=1.e-12), 'Source accounting')
    check(np.allclose(actual[2], actual[0] + actual[1], atol=1.e-12), 'Linear components')
    flips = np.random.default_rng(seed).choice([-1., 1.], size=(DRAWS, len(ids)))
    null = flips @ direct
    limit = np.quantile(null, .95, axis=0)
    worst = actual[0] - direct.max(0)
    passed = (actual[0] > np.maximum(limit, 0.)) & (actual[0] > actual[1])
    passed &= (actual[2] > 0.) & (worst > 0.)
    report = {k: v.tolist() for k, v in zip(ARMS, actual)}
    report.update(null95=limit.tolist(), deletion=worst.tolist(), passed=bool(passed.all()))
    return report, direct, null
