"""L1.13 matched perturbations and one-stage FP16 counterfactual scoring."""

import numpy as np

from l1_encode import check

DRAWS = 16
CUT = .0005


def masks(a, b):
    mu = .5 * (a + b)
    agree = (a * b > 0.) & (np.minimum(abs(a), abs(b)) >= CUT)
    chosen = mu * agree
    k = agree.sum(1)
    order = np.argsort(-abs(mu), axis=1, kind='stable')
    rank = np.argsort(order, axis=1)
    denom = np.linalg.norm(mu, axis=1)
    ratio = np.linalg.norm(chosen, axis=1) / np.maximum(denom, 1.e-30)
    return dict(mean=mu, agree=chosen, shrink=mu * ratio[:, None],
                top=mu * (rank < k[:, None]), complement=mu - chosen)


def matched(mu, chosen, strength, rng, draws=DRAWS):
    """Within each row and stratum, transfer magnitudes without donor signs."""
    out = np.zeros((draws, *mu.shape))
    rows = np.flatnonzero((chosen != 0.).any(1))
    if not len(rows):
        return out
    mean, selected, w = mu[rows], chosen[rows], strength[rows]
    bins = (w > np.median(w, 1, keepdims=True)).astype(int)
    bins += 2 * (abs(mean) > np.median(abs(mean), 1, keepdims=True))
    values = np.zeros((draws, *mean.shape))
    for k in range(4):
        live = (bins == k) & (mean != 0.)
        magnitudes = np.sort(abs(selected) * live, axis=1)[:, ::-1]
        n = (magnitudes > 0.).sum(1)
        if not n.any():
            continue
        # Assign uniform random priorities before sorting recipients by impact.
        priority = rng.random(values.shape) * live
        random_rank = np.argsort(np.argsort(-priority, axis=2), axis=2)
        recipient = (random_rank < n[None, :, None]) & live
        order = np.argsort(-abs(mean) * recipient, axis=2, kind='stable')
        targets = np.take_along_axis(magnitudes[None], np.argsort(order, axis=2), axis=2)
        values += targets * np.sign(mean)
    check(np.all(np.sort(abs(values), axis=2) == np.sort(abs(selected), axis=1)), 'Control drift')
    out[:, rows] = values
    return out


def evaluate(fit, subset, a, b, pooled, seed):
    take = np.repeat(subset, 2)
    ids, index = np.unique(fit['row'][take], return_inverse=True)
    q = fit['strength'][ids].astype('d')
    x = fit['x'][take] / q[index]
    w = fit['alpha'] * fit['lex'][subset].ravel()
    ref = (fit['sem'][subset] + fit['alpha'] * fit['lex'][subset]) > 0.

    def rounded(u):
        check(np.max(abs(u)) <= .250001, 'Bounds')
        return (q * (1. + u)).astype('f2').astype('d')

    def correct(u):
        return ((np.einsum('ij,ij->i', rounded(u)[index], x) + w) > 0.).reshape(-1, 2)

    baseline = correct(np.zeros_like(q))
    values = masks(a[ids], b[ids])
    draws = matched(values['mean'], values['agree'], q, np.random.default_rng(seed))
    wins = {k: correct(u).all(1).astype('d') for k, u in values.items()}
    wins['base'] = baseline.all(1).astype('d')
    wins['single'] = .5 * (correct(a[ids]).all(1).astype('d') + correct(b[ids]).all(1))
    wins['pooled'] = correct(pooled[ids]).all(1).astype('d')
    wins['random'] = np.mean([correct(u).all(1) for u in draws], axis=0)
    active = (rounded(values['agree']) != q).sum(1)[index].reshape(-1, 2)
    wins.update(fixed=wins['agree'] * (1. - wins['base']), lost=wins['base'] * (1. - wins['agree']),
                active=(active > 0).any(1), both=(active > 0).all(1), kept=active.mean(1),
                drift=(ref != baseline).any(1))
    return wins
