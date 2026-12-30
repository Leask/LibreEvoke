"""Matched residual targets on new titles, separate from strict grades."""

import numpy as np
import torch

from l2_bank import residuals

ARMS = ('Anchor', 'Real', 'Permuted')


def targets(teacher, initial, perm):
    true, shuffled, report = residuals(teacher, initial, perm)
    if report['support'] < 128 or report['changed'] < 128:
        raise ValueError('Insufficient identity signal')
    return dict(Anchor=np.zeros_like(true), Real=true, Permuted=shuffled), report


def penalty(z, zero, correction):
    if z.shape != zero.shape or z.shape != correction.shape or z.shape != (16,):
        raise ValueError('Misaligned off-list targets')
    step = z - zero.detach()
    return .5 * (step - step.mean() - correction.detach()).square().mean()
