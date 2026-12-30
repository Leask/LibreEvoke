"""Synthetic controls for the text-only baseline."""

import unittest

import numpy as np

from l2_dense import blend, cosine, coverage, units


class DenseTest(unittest.TestCase):
    def test_lists(self):
        q = units(np.array([[2., 0.], [0., 3.]]))
        d = units(np.array([[2., 0.], [0., -2.], [0., 8.]]))
        np.testing.assert_allclose(cosine(q, d, np.array([2, 1])), [1., 0., 1.])
        with self.assertRaises(ValueError):
            cosine(q, d, np.array([1, 1]))
        with self.assertRaises(ValueError):
            units(np.zeros((1, 2)))

    def test_fit_only(self):
        scores = np.array([1., 0., 0., 1., 2., 3.])
        y = np.array([3, 0, 0, 3, 3, 0])
        lex = np.array([1., 0., 1., 0., 1., 0.])
        lengths = np.array([2, 2, 2])
        first, a = blend(scores, lex, y, lengths, 2)
        y[-2:] = [0, 3]
        scores[-1] = 9999.
        second, b = blend(scores, lex, y, lengths, 2)
        self.assertEqual(a, b)
        np.testing.assert_equal(first[:4], second[:4])

    def test_conditional_coverage(self):
        y = np.array([3, 0, 3, 2, 0, 3, 0])
        z = np.array([0., 0., 0., 1., 2., 2., 1.])
        t = np.array([1., 0., 0., 1., 2., 2., 1.])
        alt = dict(teacher=t, blank=z, dense=-t)
        result = coverage(z, alt, y, np.array([2, 3, 2]))
        self.assertEqual(result['pairs'], 4)
        self.assertEqual(result['lists'], 2)
        self.assertEqual(result['fractions']['teacher_not_dense'], .5)
        self.assertEqual(result['fractions']['teacher_and_dense'], 0.)
        self.assertFalse(result['allow_counterfactual'])


if __name__ == '__main__':
    unittest.main()
