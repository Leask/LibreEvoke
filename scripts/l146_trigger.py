"""Intervene separately on sign and eligibility at fixed exposure."""

import numpy as np

from l1_encode import check


def treatments(student, teacher, seed):
    check(student.shape == teacher.shape and teacher.shape[1] == 2, 'Shape')
    check(np.isfinite(student).all() and np.isfinite(teacher).all(), 'Invalid')
    direction = np.sign(teacher.sum(1))
    valid = direction != 0.
    rng = np.random.default_rng(seed)
    mixed = direction.copy()
    mixed[valid] = rng.permutation(direction[valid])
    target = valid & (student * direction[:, None] <= 0.).any(1)
    other = target.copy()
    other[valid] = rng.permutation(target[valid])
    # Margins already use opposite product orders on the two sides.
    missing = np.abs(np.sign(student).sum(1)) != 2
    missing &= valid
    own = np.sign(student.sum(1))
    return dict(learned=(direction, target), mixed=(mixed, target),
                opposite=(-direction, target), all=(direction, valid),
                reassign=(direction, other), placebo=(mixed, other),
                missing=(direction, missing), blind=(mixed, missing),
                own=(own, missing & (own != 0.)))
