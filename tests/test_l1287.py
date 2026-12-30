"""Check movement identities, ties, reflection and paired contrasts."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1287_pickmotion import ARMS, contrasts, options


def test_crossed():
    p, stats = options(np.array([[5., -1.], [-3., 8.]]))
    np.testing.assert_array_equal(p[:4].argmax(1), [0, 2, 3, 1])
    np.testing.assert_array_equal(stats, [1, 1, 0, 0])


def test_flat():
    p, counts = options(np.zeros((4, 2)))
    np.testing.assert_array_equal(p, np.full((9, 8), .125))
    assert not counts.any()


def test_ties():
    p, counts = options(np.array([[2., 0.], [-2., 4.]]))
    np.testing.assert_array_equal(p[0], [.5, 0., 0., .5])
    np.testing.assert_array_equal(p[1], [.25, .5, .25, 0.])
    np.testing.assert_array_equal(counts, [1, 1, 1, 0])


def test_invariance():
    x = np.random.default_rng(4).normal(size=(8, 2))
    p, stats = options(x)
    q, counts = options(-x)
    np.testing.assert_array_equal(p, np.roll(q, 8, axis=1))
    np.testing.assert_array_equal(stats, counts)


def test_factors():
    x = np.zeros((6, 2, len(ARMS), 4))
    x[:, :, 0, 2:] = 1.
    x[:, :, 1, 2:] = .5
    result = contrasts(x)
    np.testing.assert_allclose(result['factors'], [[.75, .75], [.25, .25]])
    assert result['gate']
    x[:, :, 2, 2:] = 1.
    assert not contrasts(x)['gate']
