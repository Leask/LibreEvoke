"""CPU controls for attribution. No model weights, hidden inputs or readers."""

import unittest

import numpy as np

from l3_query_origin import measure, pair, support, trace


class Native(unittest.TestCase):
    def test_false_source(self):
        # The first position scores 2 but loses the key to the 32 higher values.
        z = np.zeros((2, 33), np.float32)
        z[0, 1:] = 3.
        z[:, 0] = (2., 1.)
        keys = np.array([np.arange(1, 33), np.arange(32)])
        top = np.take_along_axis(z, keys, axis=1)
        gate = np.ones(33, np.float32)
        gate[1] = -2.
        pooled = np.full(33, 3., np.float32)
        pooled[:2] = (1., 0.)
        raw, kept = trace(z, keys, top, gate, pooled)
        self.assertEqual((raw[0], kept[0]), (0, 1))
        self.assertEqual((raw[-1], kept[-1]), (0, 0))
        with self.assertRaisesRegex(ValueError, 'Broken pool'):
            trace(z, keys, top, gate, pooled + 1.)

    def test_boundary(self):
        scores = np.array([[2., 2.], [2., 1.]])
        gate = np.ones(2)
        top = np.array([[2.], [2.]])
        raw, kept = trace(scores, np.array([[1], [0]]), top, gate, top[:, 0])
        np.testing.assert_array_equal(raw, [0, 0])
        np.testing.assert_array_equal(kept, [1, 0])

    def test_removed_before_export(self):
        scores = np.array([[3., 2.], [0., 1.]])
        indices = np.array([[0], [1]])
        pooled = np.array([3., 1.])
        a, b = trace(scores, indices, pooled[:, None], np.ones(2), pooled)
        stats = support(scores, a, b, pooled, limit=1)
        self.assertEqual((stats['outside'], stats['outside_mismatch']), (1, 1))
        self.assertEqual(stats['first_outside_mismatch'], 2)
        self.assertEqual(stats['outside_lost_mass'], 1.)
        self.assertIsNone(support(scores, a, b, pooled)['first_outside_mismatch'])

    def test_invalid(self):
        z = np.array([[1., 2., 3.]])
        for keys, values in [([0, 1], [1., 2.]), ([2, 2], [3., 3.]), ([1, 2], [3., 2.])]:
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, 'Broken top-k'):
                trace(z, np.array([keys]), np.array([values]), np.ones(3), np.zeros(3))

    def test_extractor(self):
        scores = np.array([[2., 3.], [1., 0.]])
        hidden = np.eye(128)[:2]
        row = dict(keys=np.arange(2), weights=np.array([1., 3.]), ties=0,
                   vectors=np.stack([hidden[[0, 0]], hidden]))
        arrays = scores, np.array([[1], [0]]), np.array([[3.], [1.]]), np.ones(2), row['weights'], hidden
        data = arrays, hidden, np.eye(2), np.eye(128)[None] * .25
        got = measure(row, *data)
        self.assertEqual((got['mismatch'], got['lower'], got['changed']), (1, 1, 1))
        row['vectors'][0, 0] = hidden[1]
        with self.assertRaisesRegex(ValueError, 'Extractor mismatch'):
            measure(row, *data)


class Centered(unittest.TestCase):
    def check_pair(self, d, swap=True):
        e = np.eye(128)[:2]
        alt = e[[1, 1]] if swap else e
        return pair(np.arange(2), [1., 1.], e, alt, e, np.array(d), np.eye(128)[None] * .25)

    def test_indirect(self):
        out = self.check_pair([0., 1.])
        self.assertAlmostEqual(out['effect'], .125)
        self.assertAlmostEqual(out['bound'], np.sqrt(2) / 8)

    def test_common(self):
        for args in [([1., 1.], True), ([0., 1.], False)]:
            out = self.check_pair(*args)
            self.assertEqual((out['effect'], out['bound'], out['changed']), (0., 0., 0))
