"""Deterministic checks of the parameter-only L3.11 audit."""

from base64 import b64encode
import unittest

import numpy as np

from l3_train_heads import LEARNED
from l3_train_spectrum import contrast, cosine, spectrum, summarize, unpack


class Spectrum(unittest.TestCase):
    def test_exact(self):
        result = spectrum(np.diag([.25, .125, 0.]))
        self.assertEqual(result, dict(capped=1, fraction=.8, stable_rank=1.25, rank90=2))
        for value in (0., .250001):
            with self.assertRaisesRegex(ValueError, 'Singular mass'):
                spectrum(np.eye(3) * value)

    def test_common(self):
        shared = np.tile([10., 0.], (3, 1))
        d = np.array([[0., 1.], [0., -1.], [0., 1.]])
        self.assertGreater(cosine(*(shared + d)[:2]), .98)
        result = contrast(d, shared)
        self.assertEqual(result['cosines'], [-1., 1., -1.])
        self.assertAlmostEqual(result['coherence'], 1. / 9)
        self.assertIsNone(contrast(d * 0, shared)['coherence'])
        self.assertIsNone(cosine(d[0], d[1] * 0))

    def test_superposition(self):
        weights = np.zeros((len(LEARNED), 128, 128))
        weights[:, 0, 0] = .25
        for idx, name in enumerate(LEARNED):
            seed, _, arm = name.split('-')
            if arm == 'noise':
                weights[idx, 1, 1] = -.01 if seed == '31013' else .01
            if arm in ('first', 'both'):
                weights[idx, 2, 2] = .02
            if arm in ('second', 'both'):
                weights[idx, 3, 3] = .02
        result = summarize(weights)
        self.assertTrue(result['additive'])
        self.assertFalse(result['stronger'])  # one equal noise pair
        self.assertTrue(result['majority_mass'])
        self.assertFalse(result['majority_count'])
        weights[LEARNED.index('31011-1-both'), 2, 2] = -.02
        self.assertFalse(summarize(weights)['additive'])
        weights[1, 3, 4] = np.nan
        with self.assertRaisesRegex(ValueError, 'Parameter shape'):
            summarize(weights)

    def test_receipt(self):
        with self.assertRaisesRegex(ValueError, 'Receipt pins'):
            unpack(dict(receipt=b64encode(b'{}'), exit='', done='0' * 64))
