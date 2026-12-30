"""No hidden relevance labels in field assembly or document permutation."""

import unittest

import numpy as np

from l2_evidence import augment, decide, decompose, extra, rotate


class EvidenceTest(unittest.TestCase):
    def test_no_title_repeats(self):
        v = extra('red shirt', ('red', '', 'soft <p>cotton</p>', 'soft  cotton'))
        self.assertEqual(v, 'soft cotton')
        self.assertEqual(extra('t', ('x' * 50, None, '', 'A &amp; B')), 'x' * 32 + '\nA & B')

    def test_availability(self):
        v = ['b', 'aa', '', 'c', '', 'e']
        self.assertEqual(rotate(v, np.array([4, 2])), ['c', 'b', '', 'aa', '', 'e'])
        with self.assertRaises(ValueError):
            rotate(v, np.array([1]))

    def test_augmentation(self):
        def fake(q, d):
            self.assertEqual(d, ['y\na', 'y\na'])
            self.assertEqual(q, ['query', ''])
            return np.array([11., -2.])
        x, log = augment(fake, ['q', 'query'], ['x', 'y'], ['', 'a'], ['', 'a'],
                         np.array([1., 0.]), np.array([2., 0.]))
        self.assertEqual((log['calls'], log['reused']), (2, 1))
        self.assertEqual(x['Blank'].tolist(), [2., -2.])
        self.assertEqual(x['Own'].tolist(), [1., 11.])
        np.testing.assert_array_equal(x['Own'], x['Swap'])

    def test_fractional_credit_from_float32_logits(self):
        y = np.array([3, 2, 0])
        z = np.array([1., 1., 2.], dtype=np.float32)
        m = np.array([3])
        scores = dict(Own=y.astype(np.float32), Title=z, Swap=z, Blank=z, Hybrid=z)
        r = decide(scores, y, m)
        self.assertAlmostEqual(r['pairs']['Title']['improved'], 5. / 6., places=14)

    def test_credit(self):
        y = np.array([3, 2, 0])
        z = np.array([1., 1., 2.])
        m = np.array([3])
        p = decompose(y, z, y, m)
        self.assertAlmostEqual(p['improved'], 5. / 6.)
        self.assertAlmostEqual(p['damaged'], 0.)
        scores = dict(Own=y, Title=z, Swap=z, Blank=z, Hybrid=z)
        self.assertTrue(decide(scores, y, m)['advance'])
        scores['Swap'] = y
        self.assertFalse(decide(scores, y, m)['advance'])
