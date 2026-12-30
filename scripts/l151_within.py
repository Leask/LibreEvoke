"""Factor a posting multiplier into a prior and a relative term role."""

import numpy as np

from l1_encode import check


def variants(doc, weight, role, perm, coef, scalar):
    check((weight > 0.).all() and (coef > 0.).all() and scalar > 0., 'Invalid weight')
    t = coef[role].mean(1)
    mass = np.bincount(doc, weight)
    total = np.bincount(doc, weight * t)
    m = np.divide(total, mass, out=np.ones_like(total), where=mass > 0.)[doc]
    within = scalar * t / m
    check(np.allclose(np.bincount(doc, weight * within), mass * scalar), 'Mass drift')
    return dict(learned=t, scalar=np.full(len(doc), scalar), prior=m, within=within,
                permuted=coef[perm].mean(1))


def contributions(values):
    full, base, prior, within = (values[k] for k in ('learned', 'scalar', 'prior', 'within'))
    return dict(prior=.5 * (prior - base + full - within),
                within=.5 * (within - base + full - prior))
