"""Synthetic L2.2c attribution checks."""

import unittest

import numpy as np

from l2_factor_audit import diagnose, losses


class AuditTest(unittest.TestCase):
    def test_strict_only_and_all_tie(self):
        z = np.array([2., 1., 0., 1.])
        r = losses(z, np.array([3, 0, 1, 1]), -z, np.array([2, 2]))
        self.assertEqual(r.shape, (1, 4))
        self.assertAlmostEqual(r[0, 0], np.log1p(np.exp(-1.)))
        self.assertTrue(np.isnan(r[0, 1]))

    def test_teacher_constant_per_grade(self):
        g = np.array([3, 3, 1, 1])
        z = np.array([1., 2., 1., 0.])
        r = losses(z, g, z + 1000. * g, np.array([4]))
        self.assertAlmostEqual(r[0, 1], 0.)

    def test_separate_identity_and_flatness(self):
        g = np.array([3, 3, 1])
        z = np.array([2., 1., 0.])
        x = losses(z, g, z, np.array([3]))[0]
        y = losses(z[[1, 0, 2]], g, z, np.array([3]))[0]
        self.assertAlmostEqual(x[2], y[2])
        self.assertAlmostEqual(x[1] - y[1], x[3] - y[3])
        self.assertLess(x[3], y[3])
        self.assertAlmostEqual(losses(z * 0, g, z, np.array([3]))[0, 2], 0.)

    def test_sign_and_alignment(self):
        g = np.array([3, 3, 1])
        z = np.array([2., 1., 0.])
        data = {a: {'mixed': z if a == 'D' else -z} for a in 'ACDBST'}
        data['zero'] = {'mixed': -z}
        d = diagnose(data, g, z, np.array([3]))
        self.assertAlmostEqual(d['flat']['reductions']['D-C']['mean'], 0.)
        for field in ('strict', 'within', 'negative_alignment'):
            self.assertGreater(d[field]['reductions']['D-C']['mean'], 0.)
        with self.assertRaises(ValueError):
            losses(z, g, z[:-1], np.array([3]))


if __name__ == '__main__':
    unittest.main()
