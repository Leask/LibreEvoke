"""Tests for weak ordinal training and grouped direction controls."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1194_crossratio import cross, evaluate, orient, restrict


def test_cross_sign_survives_positive_row_and_column_scales():
    x = np.array([[2., 1., 9., 6.], [2., 0., 1., 0.], [1., 2., 3., 0.]])
    y = x * [2., 3., 10., 15.]
    assert np.sign(cross(y)).tolist() == [1, 0, -1]
    assert np.allclose(cross(y), cross(x) * 30.)


def test_encoding_order_is_independent_of_strict_side_and_winner():
    units = [dict(q=['u', 'v'], b=[1, 2, 3])]
    x, i = restrict(units, np.array([[1, 0, 2, 0]]))
    y, j = restrict(units, np.array([[0, 1, 0, 2]]))
    assert x == y == [dict(q=['u', 'v'], b=[1, 3], a=[[], []])]
    s = np.array([[1., 2.], [3., 4.]])
    assert orient(s, i).tolist() == [[4., 3., 2., 1.]]
    assert orient(s, j).tolist() == [[1., 2., 3., 4.]]


def test_same_winner_but_different_relative_margin():
    x = np.tile([2., 1., 9., 6.], (80, 1))
    first = np.arange(80) % 2 == 0
    r = evaluate(x, np.zeros_like(x), first)
    assert r['passed'] and r['native'] == r['conditional'] == 1.
    assert r['winner'] == r['lex'] == .5 and r['raw'] == 0.
    assert not evaluate(x, x, first)['passed']
