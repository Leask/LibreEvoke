"""Joint margin witnesses on fixed query support. Synthetic validation first."""

import math
from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog


class Witness(NamedTuple):
    weights: np.ndarray
    mixture: np.ndarray
    individual: float
    lower: float
    upper: float
    roundoff: float


def _probability(v):
    p = np.maximum(v, 0.)
    if not np.isfinite(p).all() or not p.sum() > 0.:
        raise ValueError('No finite certificate')
    return p / p.sum()


def joint(weights, differences, lexical, *, box):
    """Bound the best worst margin for ONE weight vector over all pairs.

    Rows are positive minus rival, including a separate lexical offset.
    box=True permits independent +/- .25 factors before weighted centering.
    box=False admits the whole nonnegative simplex at fixed total mass.
    """
    w, d, b = (np.asarray(x, dtype=float) for x in (weights, differences, lexical))
    if (w.ndim != 1 or b.ndim != 1 or d.shape != (b.size, w.size)
            or not w.size or not b.size or w.min() <= 0. or type(box) is not bool
            or not all(np.isfinite(v).all() for v in (w, d, b))):
        raise ValueError('Invalid pair system')
    mass = math.fsum(w)
    if box:
        center = d @ w
        slopes = (d - center[:, None] / mass) * w
        intercept = b + center
        bounds = [(-.25, .25)] * len(w)
        eq = {}
        individual = intercept + .25 * np.abs(slopes).sum(1)
    else:
        slopes = mass * d
        intercept = b
        bounds = [(0., None)] * len(w)
        eq = dict(A_eq=np.r_[np.ones(len(w)), 0.][None, :], b_eq=[1.])
        individual = intercept + slopes.max(1)
    scale = max(np.max(abs(slopes)), np.max(abs(intercept)), 1.e-12)
    # The last free variable is the minimum scaled margin. Negative optima
    # are valid results; do not impose a nonnegativity bound on that column.
    result = linprog(np.r_[np.zeros(len(w)), -1.],
                     A_ub=np.column_stack((-slopes / scale, np.ones(len(b)))),
                     b_ub=intercept / scale, bounds=bounds + [(None, None)],
                     method='highs-ds', options={'primal_feasibility_tolerance': 1.e-9,
                                                 'dual_feasibility_tolerance': 1.e-9}, **eq)
    if not result.success:
        raise RuntimeError(result.message)
    z = result.x[:-1]
    if box:
        t = z.clip(-.25, .25)
        x = w * (1. + t - w @ t / mass)
    else:
        x = mass * _probability(z)

    # Recompute both bounds without trusting the solver's objective. Any
    # convex mixture of rivals upper bounds their simultaneous minimum.
    p = _probability(-result.ineqlin.marginals)
    v = p @ d
    limit = w @ v
    reward = limit + .25 * (w @ abs(v - limit / mass)) if box else mass * v.max()
    lower = float(np.min(b + d @ x))
    upper = float(p @ b + reward)
    cap = float(individual.min())
    if (not np.isfinite([cap, lower, upper]).all() or np.min(x) < 0.
            or abs(x.sum() - mass) > 1.e-10 * mass
            or lower > min(upper, cap) + 1.e-9 * scale):
        raise ArithmeticError('Inconsistent witnesses')
    # Both witnesses can share cancellation error. Screen by the magnitudes
    # before subtraction, not just by agreement between the LP objectives.
    magnitude = np.max(abs(b)) + mass * np.max(abs(d))
    guard = 64. * np.finfo(float).eps * (len(b) + len(w) + 1) * magnitude
    return Witness(x, p, cap, lower, min(upper, cap), float(guard))
