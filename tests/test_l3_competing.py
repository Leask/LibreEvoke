"""Checks for the local top-k attainability assay."""

from itertools import product
import unittest

import numpy as np

from l3_competing import Problem, active, all_ratios, minimum_positive


def example(x, k=1, *, shared=False, b=None, weights=(1., 1.)):
    h = np.eye(2, 128)
    if shared:
        h[1] = h[0]
    h[np.array(weights) == 0] = 0
    data = (np.arange(2), np.array(weights), h, h)
    return Problem(data, x, np.zeros(len(x)) if b is None else b, 0, k)


class Competing(unittest.TestCase):
    def test_boundary_and_absent(self):
        self.assertEqual(active(np.array([0., 0., 0.]), 0, 2), 'inactive')
        self.assertEqual(active(np.array([1., 1., 0.]), 0, 2), 'hit')
        self.assertEqual(active(np.array([1., 1., 1.]), 0, 2), 'boundary')
        self.assertEqual(active(np.array([1., 1., 1. + 1e-12]), 0, 1), 'boundary')
        self.assertEqual(active(np.array([1., 1., 2.]), 0, 1), 'miss')

    def test_spectral_exclusion_not_box(self):
        p = example([[1., 0.], [0., 1.25]], shared=True)
        self.assertEqual(p.blockers(), (0, 1))
        result = p.assess()
        self.assertEqual(result['extra_box_witness'].iteration, 1)
        self.assertIsNone(result['matrix_witness'])
        plain = example([[1., 0.], [0., 1.25]])
        self.assertEqual(plain.blockers(), (0, 0))
        self.assertEqual(plain.assess()['matrix_witness'].iteration, 1)

    def test_joint_failure_is_not_an_exclusion(self):
        # Either rival alone loses to a corner. Together their mean is
        # always 2.125 while the target's score is fixed at two.
        p = example([[1., 1.], [2.125, 0.], [0., 2.125]])
        self.assertEqual(p.blockers(), (0, 0))
        for mode in (False, True):
            self.assertIsNone(p.search(mode))
            for doc in p.x[1:]:
                self.assertIsNotNone(example([p.x[0], doc]).search(mode))

    def test_new_entrant(self):
        # The first rival is exempt, but a previously trailing third
        # document can move ahead of both rivals in one update.
        p = example([[1., 0.], [0., 1.5], [0., 1.25], [1.75, 0.]], k=2,
                    b=[1., 1.0625, 1., .125])
        self.assertEqual(p.state, 'miss')
        result = p.assess()['matrix_witness']
        self.assertEqual(tuple(result), (1, 1, 1))

    def test_count_capped_and_lexical(self):
        p = example([[1., 0.], [1., 0.], [1., 0.]], b=[0., 1., 2.])
        self.assertEqual(p.blockers(), (1, 1))
        self.assertEqual(p.assess()['state'], 'miss')

    def test_orthogonal_equals_box(self):
        rng = np.random.default_rng(318)
        for _ in range(32):
            p = example(rng.uniform(size=(15, 2)), 4, weights=(.5, 1.5))
            raw = p.gap[:, None] + p.c @ np.array(list(product((-.25, .25), repeat=2))).T
            n = min(4, np.count_nonzero(raw.min(axis=1) > p.pad))
            self.assertEqual(p.blockers(), (n, n))

    def test_nuclear_compression_and_attainment(self):
        rng = np.random.default_rng(181)
        a = rng.normal(size=(2, 8, 128))
        h, e = a / np.linalg.norm(a, axis=2, keepdims=True)
        inputs = (np.arange(8), np.arange(1., 9.), h, e)
        p = Problem(inputs, rng.uniform(size=(20, 8)), rng.uniform(size=20), 0)
        for i in (1, 4, 7):
            full = (e.T * p.c[i]) @ h
            u, s, v = np.linalg.svd(full)
            test = p.matrix(i)
            self.assertAlmostEqual(s.sum(), np.linalg.svd(test, compute_uv=False).sum())
            response = -.25 * u @ v
            offsets = np.sum((e @ response) * h, axis=1)
            self.assertAlmostEqual(p.c[i] @ offsets, -.25 * s.sum())
            self.assertLessEqual(s.sum(), abs(p.c[i]).sum() + 1e-12)

    def test_exact_crossings(self):
        from fractions import Fraction

        # Simultaneous losses and gains: no positive line right at the tie.
        self.assertEqual(minimum_positive([1, -1], [-1, 1]), (0, 0))
        self.assertEqual(minimum_positive([1, 0], [0, 1]), (0, 1))
        self.assertEqual(minimum_positive([1, 1], [0, 0]), (0, 0))
        self.assertEqual(minimum_positive([1, -2], [-2, 1]), (0, 0))
        self.assertEqual(minimum_positive([1, -2], [-.25, 1]), (0, 1))
        rng = np.random.default_rng(183)
        for _ in range(80):
            x, y = rng.integers(-4, 5, (2, 20)).tolist()
            points = {Fraction(0), Fraction(1)}
            points.update(Fraction(a, a - b) for a, b in zip(x, y)
                          if a * b < 0)
            direct = min(sum(a * (1 - t) + b * t > 0 for a, b in zip(x, y))
                         for t in points)
            self.assertEqual(minimum_positive(x, y)[1], direct)

    def test_switching_rivals(self):
        # Each endpoint has a different winning rival. The middle can
        # either have two winners or none, entirely within the same setup.
        p = example([[2., 2.], [3., 3.], [1., 1.]], b=[1., 0., 3.])
        self.assertEqual(all_ratios(p)['box'], (False, True))
        p = example([[2., 2.], [3., 3.], [1., 1.]], b=[4., 0., 5.])
        self.assertEqual(all_ratios(p)['spectral'], (False, False))
        self.assertEqual(active(.5 * p.base, 0, 1), 'hit')

    def test_zero_lexical_target(self):
        from l3_competing_reports import vetoes

        x = [[1., 1.]] + [[2., 2.]] * 10
        for m in (9, 10):
            p = example(x, 10, b=[0.] * (11 - m) + [1.] * m)
            row = dict(hybrid=p.assess(), sae=example(x, 10).assess(),
                       lexical=active(p.b, 0, 10))
            self.assertEqual(row['lexical'], 'inactive')
            self.assertEqual(vetoes(p, row)['box'], (m == 10, m == 10))
        row['lexical'] = 'miss'
        with self.assertRaisesRegex(ValueError, 'Endpoint contradiction'):
            vetoes(p, row)

    def test_wrong_target(self):
        from l3_competing_reports import off_diagonal

        rng = np.random.default_rng(318)
        for k in (1, 3, 10):
            for _ in range(32):
                scores = rng.integers(0, 12, 16).astype(float)
                scores[1] = scores[3] + 1e-10
                want = sum(active(scores, i, k) == 'hit' for i in range(1, len(scores)))
                self.assertEqual(off_diagonal(scores, 0, k), want)

    def test_paired_direction(self):
        from l3_competing_reports import paired

        row = dict(hybrid=dict(state='miss', spectral=10, box=1, matrix_witness=None,
                               extra_box_witness=(1, 9, 0)),
                   sae=dict(state='hit'), lexical='miss')
        self.assertEqual(paired([row]), {'spectral': {'excluded/hit/miss': 1},
                                         'box': {'witness/hit/miss': 1}})

    def test_empty_keys_and_errors(self):
        p = example([[1., 9.], [1., 2.]], weights=(1., 0.))
        self.assertEqual(p.state, 'boundary')
        with self.assertRaises(ValueError):
            example([[0., 1.], [np.nan, 1.]])
        with self.assertRaises(ValueError):
            example([[0., 1.], [1., 1.]], b=[-1., 2.])
        with self.assertRaises(ValueError):
            example([[0., 1.], [1., 1.]], k=2)
