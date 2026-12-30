"""Exact controls for panel energy, duplicate IDs and cutoff sensitivity."""

import unittest

import numpy as np

from l3_bounded_calibration import blocks, calibrate, compare, same_ranks, scatter, sensitivity


class BoundedCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.docs = np.array([[1., 4.], [4., 0.], [-8., 5.]])
        self.slots = np.array([0, 2, 2, 2, 0, 1, 1])
        self.q = np.eye(2)
        self.lex = np.eye(2, len(self.slots))

    def test_scatter(self):
        values = self.docs[self.slots]
        delta = values - values.mean(axis=0)
        original = self.docs.copy()
        for width in (1, 3, 99):
            actual = scatter(self.docs, self.slots, width)
            np.testing.assert_allclose(actual, delta.T @ delta, atol=1.e-12, rtol=0.)
        np.testing.assert_array_equal(self.docs, original)
        self.assertFalse(np.allclose(scatter(self.docs, np.arange(3), 1), actual))

    def test_reject(self):
        for bad in (np.array([]), np.array([-1, 1]), self.slots + 1):
            with self.assertRaises(ValueError):
                list(blocks(self.docs, bad, 2))
        for flag in (False, True):
            for bad in (self.lex[:1], -self.lex, self.lex * 0, self.lex[:, 1:]):
                with self.assertRaises(ValueError):
                    calibrate(self.q, self.docs, self.slots, bad, 2, moments=flag)
            with self.assertRaises(ValueError):
                calibrate(self.q, self.docs, self.slots, self.lex, 0, moments=flag)
        self.docs[1, 0] = np.nan
        with self.assertRaises(ValueError):
            scatter(self.docs, self.slots, 1)

    def test_order(self):
        ref = np.array([-2., 0., 0., 1.])
        self.assertTrue(same_ranks(ref, ref * 2))
        self.assertFalse(same_ranks(ref, -ref))
        self.assertFalse(same_ranks(ref, np.array([-2., 0., 0.5, 1.])))
        rows = sensitivity()
        self.assertEqual([r['same'] for r in rows], [False, True, False])
        self.assertAlmostEqual(rows[1]['ndcg10'], rows[2]['ndcg10'] / 2.)
        self.assertGreater(rows[1]['ndcg10'], rows[0]['ndcg10'])

    def test_control(self):
        for seed in (17, 41, 103):
            for stats in compare(seed)['modes'].values():
                self.assertLessEqual(stats['error'], 1.e-12)
                self.assertEqual(stats['passed'], stats['changed'] == 0 and stats['metrics'] <= 1.e-12)


if __name__ == '__main__':
    unittest.main()
