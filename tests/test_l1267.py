"""Verify matched control, decisions and ambiguous orientation."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1267_signblend import choose, evidence, null, observe


def test_exact_matched_null_and_singleton():
    actions = np.array([0, 1, 2, 2, 0])
    sizes = np.array([2, 2, 2, 2, 1])
    wrong, binary = null(actions, sizes)
    np.testing.assert_allclose(wrong[0], [0., 1. / 3, 2. / 3])
    np.testing.assert_array_equal(binary[0], [0., 0., 1.])
    np.testing.assert_array_equal(binary[2], [.5, 0., .5])
    np.testing.assert_array_equal(wrong[4], [1., 0., 0.])
    np.testing.assert_allclose(wrong.sum(0), np.bincount(actions))


def test_cancellation_vs_silence():
    g = np.array([2, 1, 1])
    z = np.array([[1., 1., 1.], [0., 1., 2.], [2., 1., 0.]])
    assert observe(g, z)[1] == [2, 0]
    assert observe(g, z * 0.)[1] == [0, 0]
    decisions = np.array([[2, 0], [1, -1], [1, 1]])
    act, _, _, shared = choose(np.ones((3, 3, 2)), decisions)
    np.testing.assert_array_equal(act, [1, 0, 2])
    assert shared == 1


def test_either_direction_coverage():
    votes = np.zeros((1, 2, 2, 2, 2), dtype=int)
    votes[0, 0, 0] = [[2, 2], [1, 1]]
    votes[0, 1, 0] = [[1, 1], [1, -1]]
    base = np.ones((1, 2, 2, 3)) / 3.
    assert evidence(votes, base)[0] == [2, 2, 2, 2, 1, 2. / 3]
