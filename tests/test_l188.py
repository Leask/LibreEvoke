"""Atomic support and symmetric attribution tests."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l188_corners import attribution, classes, partition, split


def test_valid_support():
    codes = np.array([1, 4, 2, 8, 3, 12, 5, 10, 15])
    np.testing.assert_array_equal(classes(codes), [0, 0, 0, 0, 1, 1, 2, 2, 3])
    with pytest.raises(ValueError, match='support'):
        classes(np.array([9]))


def test_residual():
    v = np.array([[[1., 2.], [2., 4.]], [[2., 0.], [0., 2.]], np.zeros((2, 2))])
    approx, err = split(v)
    np.testing.assert_allclose(err[[0, 2]], 0.)
    np.testing.assert_allclose(approx[1], 1.)
    np.testing.assert_allclose(approx + err, v)


def test_all_shapes_and_net():
    rows = np.arange(4).reshape(1, 4)
    signals = (np.array([0, 4, 6, 8, 9]), np.array([0, 1, 2, 3, 1, 3, 2, 3, 3]),
               np.ones(9), np.array([1., 1., 1., 1., 1., -1., 1., -1., 1.]))
    z, count, mass = partition(rows, signals, np.ones(4), np.ones(4))
    np.testing.assert_array_equal(count, [1, 1, 1, 1])
    np.testing.assert_array_equal(mass, [1, 2, 2, 4])
    np.testing.assert_array_equal(z[0, :, 4], [1, -1, -1, 1])
    np.testing.assert_array_equal(z[0].sum(1), [4, 0, 0, 1])
    old, new, a, _ = attribution(np.array([[0., .1, .5, .2]]), z, True)
    np.testing.assert_array_equal(old, [[0, -1]])
    np.testing.assert_array_equal(new, [[1, 1]])
    np.testing.assert_allclose(a.sum(0), [[1., 2.]])
