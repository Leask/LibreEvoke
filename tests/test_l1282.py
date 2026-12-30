"""Check signed spherical centroids, strict ties and fallback."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1282_wincap import estimate, fit, outcomes, weights


def test_strict_ties():
    x = np.array([[1, 1, 1, 0, -1, -1], [1, 0, -1, -1, 0, -1]])
    np.testing.assert_array_equal(outcomes(x), [[1, 0], [0, -1]])
    mask, linear = weights(x, np.array([1, 0, 1, 0, 1, 0]))
    np.testing.assert_array_equal(mask, [0, 0])
    np.testing.assert_array_equal(linear, [1, -1])


def test_chord_and_reflection():
    x = np.eye(6)[:2]
    y = np.array([[2, 1], [1, 2]])
    v, length = fit(x, y)
    np.testing.assert_allclose(v, (x[0] - x[1]) / np.sqrt(2))
    assert length == pytest.approx(1 / np.sqrt(2))
    np.testing.assert_array_equal(v, fit(-x, y[:, ::-1])[0])


def fixture():
    axes = np.eye(6)[[0, 0]].reshape(2, 1, 6)
    return axes, np.tile([[[[1, 1], [-1, -1]]]], (2, 1, 1, 1)), np.zeros(2)


def test_consistency():
    x, y, native = fixture()
    main, moment, stat = estimate(x, y, native)
    assert stat['counts'] == [1, 1] and stat['stable']
    np.testing.assert_array_equal(main, moment)
    np.testing.assert_array_equal(main, x[0, 0])
    x[0] *= -1
    main, _, stat = estimate(x, y, native)
    assert not stat['stable'] and stat['cosine'] == -1
    assert not main.any()


def test_no_wins():
    x, y, native = fixture()
    main, moment, stat = estimate(x, y, native + 1)
    assert not stat['stable'] and not main.any()
    assert moment.any()


def test_no_packed_values():
    x, y, native = fixture()
    with pytest.raises(Exception, match='Primary comparisons only'):
        estimate(x, y + 3, native)
