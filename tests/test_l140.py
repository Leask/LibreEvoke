"""Interaction checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l140_run import canonical, force, orientation


def test_preference_blind_order():
    keys = np.array([[3, 2], [3, 1], [7, 2], [7, 1]])
    ix = np.array([[0, 1, 3, 2], [2, 3, 1, 0]])
    edges, human = canonical(ix, keys)
    assert edges.tolist() == [[1, 0, 2, 3]] * 2
    assert human.tolist() == [-1, 1]


def test_shift_invariant_except_strict():
    m = np.array([[1., 2.], [-1., -3.]])
    pairs = np.array([[0, 1], [0, 1]])
    a = orientation(m, m, pairs)
    b = orientation(m + [5., -5.], m, pairs)
    assert np.array_equal(a['learned'], b['learned'])
    assert (b['strict'] == 0).all()
    assert a['scrambled'].sum() == 0.


def test_pair_gradient_contrast():
    y = np.array([1., -1., 0.])
    x = np.array([[1., -1.], [-1., -1.], [0., 0.]])
    assert force(y, x, True).tolist() == [0., 1., 0., 0., 0., 0.]
    assert force(y, x, False).tolist() == [1., 1., 0., 0., 0., 0.]
