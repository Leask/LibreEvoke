"""Embargo and positive-slot exposure checks."""

import unittest

import numpy as np

from l2_answer_metrics import reference
from l2_projection_exposure import changes, credits, exposure, ratios, route
from l2_projection_mine import embargo, shortlist


class MineTest(unittest.TestCase):
    def test_embargo(self):
        rows = [('1#0', 'A', 'X'), ('2#0', ' B ', 'Y'), ('1#2', '', ''),
                ('3#0', 'a', ' y '), ('4#0', 'b', 'x'), ('5#0', '', '')]
        bits = embargo(lambda: iter(rows), {'2#0'}, {0: 2}, len(rows))
        np.testing.assert_array_equal(bits, [2, 31, 2, 31, 31, 0])

    def test_lists(self):
        x = np.ones(640)
        safe = np.ones((2, len(x)), dtype=bool)
        safe[0, :17] = False
        safe[1, :330] = False
        h, b = shortlist(x, safe, [20, 21, 22])
        np.testing.assert_array_equal(h[0], np.r_[17:20, 23:52])
        np.testing.assert_array_equal(b[0, 16:21], [99, 98, 100, 97, 101])
        np.testing.assert_array_equal(h[1], np.arange(330, 362))
        np.testing.assert_array_equal(b[1], h[1])

    def test_brute(self):
        gen = np.random.default_rng(8401)
        x = gen.integers(0, 100, size=1024).astype(float)
        safe = gen.random((5, len(x))) < .16
        own = [1, 17, 188]
        head, band = shortlist(x, safe, own)
        order = sorted(range(len(x)), key=lambda i: (-x[i], i))
        for k, usable in enumerate(safe):
            valid = [i for i in order if usable[i] and x[i] > 0. and i not in own]
            np.testing.assert_array_equal(head[k], valid[:32])
            near = sorted(valid[16:], key=lambda i: abs(order.index(i) - 99))
            np.testing.assert_array_equal(band[k], valid[:16] + near[:16])

    def test_credit(self):
        rng = np.random.default_rng(841)
        pos = np.arange(11)
        for _ in range(20):
            scores = rng.integers(0, 8, size=234)
            observed = credits(scores, pos)[0].sum(0)
            expected = reference(scores, pos, np.full(len(pos), 3), np.zeros(len(pos), bool))
            np.testing.assert_allclose(observed, expected[:2], atol=1.e-12, rtol=0.)

    def test_precedence(self):
        x = np.array([2., 2., 2., 3.])
        y = np.array([4., 4., 2., 3.])
        events = list(changes(x, y, np.arange(2), np.arange(2)))
        self.assertEqual(len(events), 2)
        np.testing.assert_allclose(events[0][-1], [.25, .75])
        np.testing.assert_allclose(events[1][-1], [.4, .6])

    def test_known_only(self):
        x = np.array([.1, .2, 0.])
        y = np.array([.3, .2, 0.])
        events = changes(x, y, np.arange(2), np.array([0]))
        a = exposure(events, {}, None, None)
        self.assertGreater(a[0, -1], 0.)
        self.assertEqual(a[:, :-1].sum(), 0.)

    def test_movement(self):
        rows = [(0, .2, np.array([1, 2]), np.array([.75, .25]))]
        slates = dict(Bank=[[2]], Head=[[1]], Band=[[1, 2]])
        safe = np.ones((1, 3), bool)
        a = exposure(rows, slates, safe, np.array([True, True, False]))
        np.testing.assert_allclose(a[0], [.05, .15, .2, .2, .05, .2, 0.])

    def test_decision(self):
        sample = np.array([[[.1, .9, .87, .95, .85, 1., 0.], [.0, .0, .5, 1., 1., 1., 0.]]])
        draws = np.zeros((4, 1), dtype=int)

        def choose():
            return route(dict(A=ratios(sample, np.array([0]), draws)))

        self.assertEqual(choose(), 'Band')
        sample[0, 0, 2] = .7
        self.assertEqual(choose(), 'Head')
        sample[0, 0, 1] = .49
        self.assertEqual(choose(), 'Stop')
