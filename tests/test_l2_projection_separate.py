"""Projection identities, false alignment and grouping."""

import unittest

import numpy as np

from l2_projection_separate import aggregate, next_step, pairs, terms


class SeparateTest(unittest.TestCase):
    def test_reconstruct(self):
        rng = np.random.default_rng(8601)
        x, y = rng.normal(size=(2, 11, 32))
        want = [np.corrcoef(a, b)[0, 1] for a, b in zip(x, y, strict=True)]
        np.testing.assert_allclose(terms(x, y).sum(1), want)
        np.testing.assert_allclose(terms(x, y), terms(2. * x + 5., 8. * y - 2.))
        np.testing.assert_allclose(terms(y, y).sum(1), 1.)

    def test_spurious_success(self):
        gap = np.repeat([40., -40.], 16)[None, :]
        local = np.tile(np.arange(16) - 7.5, 2)[None, :]
        teacher, student = gap + local, gap - local
        contributions = terms(student, teacher)
        self.assertGreater(contributions.sum(), .97)
        self.assertLess(contributions[0, :2].max(), 0.)
        np.testing.assert_array_equal(pairs(student, teacher), np.zeros((1, 2)))

    def test_ties(self):
        x = np.arange(32, dtype=float)[None, :]
        y = x.copy()
        y[:, :16] = 0.
        self.assertTrue(np.isnan(pairs(x, y)[0, 0]))
        np.testing.assert_equal(pairs(y, x), [[.5, 1.]])
        with self.assertRaises(ValueError):
            terms(x, np.ones_like(x))

    def test_grouping(self):
        ids = [np.array([0, 1])] * 4
        blocks = [dict(x=np.array([[1.], [j if j else np.nan]])) for j in range(4)]
        result = aggregate(ids, blocks, 2)['x']
        self.assertEqual(result, dict(mean=[1.5], undefined=[0], missing_exposures=[1]))
        with self.assertRaises(ValueError):
            aggregate(ids[:-1], blocks[:-1], 2)

    def test_priority(self):
        self.assertEqual(next_step(True, [0., 0., 0.], [0., 0.]), 'Replicate')
        self.assertEqual(next_step(False, [.1, -.1, .3], [.1, 0.]), 'Separate')
        self.assertEqual(next_step(False, [.1, -.1, .3], [.1, .2]), 'PositiveLink')
        self.assertEqual(next_step(False, [.1, -.1, -.3], [.1, -.1]), 'Support')
        self.assertEqual(next_step(False, [.1, -.1, .3], [.1, None]), 'Undefined')
