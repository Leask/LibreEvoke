import unittest

import numpy as np

from l2_tokenflux import assemble, interaction, spans


class FluxTest(unittest.TestCase):
    def test_offsets(self):
        text = 'ab c!'
        positions = [(0, 0), (0, 2), (3, 4), (4, 5), (0, 0)]
        got = spans(text, positions, [1, 0, 0, 0, 1], np.random.default_rng(0))
        self.assertEqual(got, [(2, 0, 2, 'c!'), (3, 3, 4, 'ab !')])
        positions[2] = (1, 4)
        self.assertEqual(spans(text, positions, [1, 0, 0, 0, 1], np.random.default_rng(0)), [])

    def test_duplicate_and_short(self):
        self.assertFalse(spans('xx', [(0, 0), (0, 1), (1, 2)], [1, 0, 0], np.random.default_rng(1)))
        with self.assertRaises(ValueError):
            spans('a', [(0, 2)], [0], None)

    def test_contrast(self):
        data = {'a': np.array([1., 0.]), 'b': np.array([0., 1.])}
        items = [(2, 0, 1, 'b'), (3, 1, 2, 'a')]
        t = assemble(items, data, np.eye(2), 2)
        np.testing.assert_allclose(t, [[.5, -.5], [-.5, .5]])
        x = np.array([3., 5.])[None, :] - np.array([[0., 1.], [1., 0.]])
        np.testing.assert_allclose(t, interaction(x + np.array([[9.], [-1.]])))
        self.assertEqual(assemble([], {}, np.eye(2), 2).shape, (0, 2))
        with self.assertRaises(ValueError):
            interaction(np.array([[1., 2.]]))
