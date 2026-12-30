"""Numerical and fold isolation checks for the incremental gain model."""

import unittest

import numpy as np
from scipy.optimize import check_grad

from l2_lexutility import crossfit, loss, permutation, pick, target, transform


class UtilityTests(unittest.TestCase):
    def test_gradient(self):
        x = np.array([[1., -.2], [1., .1], [1., .8]])
        y = target(np.array([-.1, .5, .0]))
        w = np.array([.1, .2, .7])
        p = np.array([.01, .2, -.1, .3])
        err = check_grad(lambda z: loss(z, x, y, w)[0], lambda z: loss(z, x, y, w)[1], p)
        self.assertLess(err, 1.e-6)

    def test_fit_scaling(self):
        train = np.array([True, True, False])
        x, mu, sd = transform([np.array([[-2.], [2.], [80.]])], train)
        self.assertEqual(mu.item(), 0.)
        self.assertEqual(sd.item(), 2.)
        np.testing.assert_array_equal(x[:, 1], [-1., 1., 5.])

    def test_fold_no_leak(self):
        owner = np.repeat(np.arange(10), 3)
        folds = np.arange(10) % 5
        block = np.tile([1., -1., 0.], 10)[:, None]
        gain = .2 * block[:, 0]
        pred, _, _ = crossfit([block], gain, owner, folds)
        self.assertTrue((pred[gain > 0] > 0).all())
        self.assertTrue((pred[gain < 0] < 0).all())
        held = folds[owner] == 2
        gain[held] *= -1.
        again, _, _ = crossfit([block], gain, owner, folds)
        np.testing.assert_allclose(pred[held], again[held], atol=1.e-12, rtol=0.)

    def test_permute_and_original_offsets(self):
        owners = np.array([0, 0, 0, 2, 2])
        order = permutation(owners)
        np.testing.assert_array_equal(owners, owners[order])
        np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
        result = pick([.2, .2, .1, -.1, 0.], owners, [3, 4, 5, 8, 9], 3)
        np.testing.assert_array_equal(result, [3, -1, -1])
