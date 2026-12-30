"""Shrinking a residual to a common realized mass must preserve direction."""

import unittest

import numpy as np

from l2_projection import ARMS
from l2_projection_match import compare, match


class MassTest(unittest.TestCase):
    def test_zero_query_and_opposite_control(self):
        w = np.array([[1., 1.], [1., 2.]])
        ds = {k: np.array([[.1, -.1], [.4, -.2]]) for k in ARMS}
        ds['Mean'] *= .25
        ds['Wrong'][0] = 0.
        out, budget, _ = match(w, ds)
        np.testing.assert_allclose(budget, [0., .1 / 3.])
        np.testing.assert_allclose(out['Token'], [[0., 0.], [.1, -.05]])
        np.testing.assert_array_equal(out['Reverse'], -out['Token'])

    def test_invalid_mass(self):
        w = np.ones((2, 2))
        with self.assertRaises(AssertionError):
            match(w, {k: .3 * w for k in ARMS})

    def test_three_terms(self):
        original = {k: np.ones((6, 4)) * .3 for k in (*ARMS, 'Hybrid')}
        original['Token'] += .1
        scores = dict(original, Reverse=original['Human'], Token=original['Token'] - .03)
        scores['Mean'] = original['Mean'] - .01
        result = compare(np.arange(6), original, scores)['Mean']['ndcg']
        np.testing.assert_allclose(result['ci'], [.08, .08])
        self.assertAlmostEqual(result['token_extra'], .03)
        self.assertAlmostEqual(result['control_trim'], -.01)


if __name__ == '__main__':
    unittest.main()
