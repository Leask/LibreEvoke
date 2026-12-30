"""Independent arithmetic checks for the frozen evidence-support probe."""

from fractions import Fraction
from itertools import permutations
import unittest

import numpy as np

from l3_support import (
    UNIT, contrasts, exposure, lexical, measure, products, sparse, wins,
)
from l3_support_run import entities


class ReadoutTests(unittest.TestCase):
    def test_delete_pair_removes_two_axes(self):
        h = np.random.default_rng(304).integers(-2, 3, (8, 8)) / 2
        audits = measure(h)

        def point(mat):
            a = np.mean(mat.diagonal())
            b = np.mean([x for (i, j), x in np.ndenumerate(mat) if i != j])
            return np.array([a, b, a - b])

        loo = [point(np.delete(np.delete(h, i, axis=0), i, axis=1)) for i in range(8)]
        expected = point(h)
        widths = 1.96 * np.std(loo, axis=0) * np.sqrt(7)
        for i, key in enumerate(('own', 'other', 'corrected')):
            np.testing.assert_allclose(audits[key], expected[i] + widths[i] * np.arange(-1, 2)[[1, 0, 2]])

    def test_document_only_nuisance(self):
        h = np.tile([1., .5, 1., 0.], (4, 1))
        self.assertEqual(measure(h)['corrected'], [0.] * 3)

    def test_exact_average_permutations(self):
        rng = np.random.default_rng(314)
        q = rng.integers(1, 5, (4, 3))
        d = rng.integers(1, 7, (8, 3))
        q[:, 1] = 0
        d[::2, 2] = 0

        def matrix(a):
            return sparse((np.tile(np.arange(3), (len(a), 1)), a / UNIT))

        cells, stats = products(matrix(q), matrix(d))
        self.assertEqual(stats['visits'][0], 48)
        h = {}
        for name, (a, den) in cells.items():
            h[name] = wins(a, den)
            for (i, j), value in np.ndenumerate(a):
                x, y = q[i], d[j]
                if name == 'binary':
                    self.assertEqual(value, ((x > 0) & (y > 0)).sum())
                    continue

                def spread(z, apply):
                    if not apply:
                        return [z]
                    out = []
                    for p in permutations(z[z > 0]):
                        row = z.copy()
                        row[z > 0] = p
                        out.append(row)
                    return out

                fq = name in ('flat_q', 'flat_both')
                u = spread(x, fq)
                v = spread(y, name in ('flat_d', 'flat_both'))
                actual = Fraction(int(value), 1 if den is None else int(den[j]))
                if fq:
                    actual *= Fraction(int(x.sum()), int((x > 0).sum()))
                expected = sum(int(l @ r) for l in u for r in v)
                self.assertEqual(actual, Fraction(expected, len(u) * len(v)))
        contrasts(h)

    def test_cross_product_overflow_and_ties(self):
        n = 12
        x = 2 ** 58
        values = np.tile([x, 2 * x, x - 1, 2 * x] * 6, (n, 1)).astype(np.int64)
        sizes = np.array([100, 200] * n)
        own = wins(values, sizes)
        self.assertTrue(np.array_equal(own[0], [.5, 0] * 6))
        self.assertAlmostEqual(exposure(values, sizes, 1)['10'], 10 / 18)
        self.assertAlmostEqual(exposure(values, sizes, 0)['10'], 5 / 18)
        self.assertEqual(exposure(values, sizes, 0)['100'], 1)

    def test_lexical_and_restoration(self):
        triples = [('red shoe', 'red bag', 'red satin coat'),
                   ('box', 'one box', 'two boxes box')]
        _, docs, index = entities(triples)
        self.assertEqual([docs[i] for i in index], [p for _, a, b in triples for p in (a, b)])
        _, tf, bm, _ = lexical(triples)
        self.assertEqual(tf[0, 0], tf[0, 1])
        self.assertGreater(bm[0, 0], bm[0, 1])
        with self.assertRaises(ValueError):
            lexical([('red', 'red coat', 'blue coat')])

    def test_no_postings(self):
        with self.assertRaises(ValueError):
            sparse((np.array([[0]]), np.array([[0.]])))
