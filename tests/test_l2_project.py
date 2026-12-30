"""Block isolation, dispersion matching, and in-support ridge."""

import unittest

import numpy as np

from l2_project import background, error, project, target


class TestProject(unittest.TestCase):
    def test_exclusion(self):
        x = np.array([0., 990., 991., 2., 2., 1.])
        np.testing.assert_array_equal(background(x, 1, 3, 3), [3, 4, 5])
        with self.assertRaises(ValueError):
            background(x, 1, 5, 3)

    def test_ridge(self):
        x = np.eye(2)
        q = np.ones(2)
        r = np.array([.375, -.375])
        got = project(x, r, q)
        np.testing.assert_array_equal(got, [1.25, .75])
        np.testing.assert_array_equal(project(x, r * 8, q), [1.5, .5])
        np.testing.assert_array_equal(project(x + 1, r, q), got)
        self.assertLess(error(got, q, r), error(q, q, r))

    def test_scale(self):
        x = np.array([1., 2., 3.])
        np.testing.assert_allclose(target(x, x * 2 + 9), 0.)
        np.testing.assert_allclose(target(x, np.ones(3)), 0.)
        np.testing.assert_allclose(target(x, -x), [2., 0., -2.])
        with self.assertRaises(ValueError):
            project(np.eye(2), x, x)
