"""Check strict endpoints, ties and protection without product data."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1295_reservemix import choices, compare, reserve


def test_excluded_slots_ties_and_padding():
    x = np.array([[0., 1., 1., 1., 2., -1.]])
    z = reserve(x, np.array([[1]]), 5)
    np.testing.assert_equal(z, [[4, 2, 3, -1, -1]])
    assert x[0, 1] == 1.


def case():
    ids = np.array([0, 1])
    w = np.array([1., 1 / 64.])
    extra = np.array([[2, 3], [4, -1]])
    df = np.array([2, 3, 4, 0, 3])
    gap = np.zeros((6, 3))
    gap[:, 0] = [1., -1., 5., 6., 4., 0.]
    return ids, w, extra, df, gap, np.ones((4, 3))


def test_df_movement_and_deletion():
    got = choices(*case())
    np.testing.assert_equal(got[:, 0] * 64., [1., 2., 0., 5., 5., 7.])
    np.testing.assert_equal(got[:, 1:], [[1, -1], [1, 0], [-1, -1], [1, 4], [1, 4], [1, 3]])


def test_private_tie_veto_and_negative_margin_not_protected():
    x = case()
    x[4][4, 1] = -1.
    x[5][2, 1] = 1 / 64.
    assert choices(*x)[4, 0] == 0.
    x[5][2, 1] = -2.
    assert choices(*x)[4, 0] > 0.


def test_control_can_differ_between_sides():
    b = np.ones((2, 4, 2, 3))
    b[:, :, :, 0] = -1.
    r = np.array([1., 2., 0., 1.])
    g = np.ones((4, 6)) * 2.
    g[:, :2] = [[2., 0.], [0., 0.], [0., 2.], [1., 1.]]
    result = compare(b, r, g)
    assert result['union']['necessary'] == 1
    assert result['union']['common'] == 2
