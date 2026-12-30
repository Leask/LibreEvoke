"""Fixed-temperature distillation transfer and centered gate diagnostics."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, xlogy

from l1_encode import check


def temperature(base, aux):
    i, j, wt, target, _ = aux
    m = base[i] - base[j]
    p = target['learned']
    scale = np.sqrt(wt @ m ** 2)
    check(np.isfinite(scale) and scale > 0., 'Scale')
    x = m / scale

    def derivative(t):
        return wt @ (x * (expit(t * x) - p))

    check(derivative(0.) < 0. < derivative(100.), 'No positive interior solution')
    return float(brentq(derivative, 0., 100.) / scale)


def measure(scores, aux, beta):
    i, j, wt, target, _ = aux
    p = target['learned']
    entropy = -xlogy(p, p) - xlogy(1. - p, 1. - p)
    kl = {}
    for name, v in scores.items():
        z = beta * (v[i] - v[j])
        kl[name] = float(wt @ (np.logaddexp(0., z) - p * z - entropy))
        check(np.isfinite(kl[name]) and kl[name] >= -1.e-10, 'Invalid divergence')
    base = scores['lexical']
    prob = expit(beta * (base[i] - base[j]))
    r = beta * wt * (p - prob)
    g = np.bincount(i, r, minlength=len(base)) - np.bincount(j, r, minlength=len(base))
    return kl, g


def alignment(d, pos, owner, terms, gradient, t):
    """Lift negative score gradient to pre-centering slot coordinates."""
    row, slot, impact = terms
    ok = pos >= 0
    ids = pos[ok]
    n = len(t)
    check(n == len(owner) and n > ids.max(), 'Peak identity')
    mass = d.data[ok].astype(float)
    total = np.bincount(owner, np.bincount(ids, mass, minlength=n), minlength=d.shape[0])
    use = pos[slot] >= 0
    z = np.bincount(slot[use], gradient[row[use]] * impact[use] * .25,
                    minlength=d.nnz)[ok]
    raw = np.bincount(ids, z, minlength=n)
    sums = np.bincount(owner, raw, minlength=d.shape[0])
    ratio = np.divide(sums, total, out=np.zeros_like(sums), where=total > 0.)
    z -= mass * ratio[owner[ids]]
    peak = np.bincount(ids, z, minlength=n)
    slot_cap = np.abs(z).sum()
    cap = np.abs(peak).sum()
    check(slot_cap + 1.e-12 >= cap > 0., 'Gradient norm')
    numerator = peak @ t
    mean = np.bincount(owner, np.bincount(ids, mass, minlength=n) * t,
                       minlength=d.shape[0])
    mean = np.divide(mean, total, out=np.zeros_like(mean), where=total > 0.)
    shift = np.r_[.25 * (t - mean[owner]), 0.]
    delta = np.bincount(row, impact * shift[pos[slot]], minlength=len(gradient))
    check(np.isclose(gradient @ delta, numerator, atol=1.e-11, rtol=1.e-9), 'Derivative drift')
    return dict(slot=float(slot_cap), token=float(cap), keep=float(cap / slot_cap),
                fraction=float(numerator / cap), sign=float(peak @ np.sign(t) / cap),
                amplitude=float(np.abs(peak) @ np.abs(t) / cap))
