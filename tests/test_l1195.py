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

from l1195_lexgap import classes, restore, result


def test_cross_and_raw_disagreement_is_not_a_tie():
    x = np.array([[1., 1., 4., 4.], [0., 0., 3., 2.], [3., 2., 5., 6.], [1., 0., 1., 0.]])
    assert classes(x).tolist() == [0, 1, 2, 3]
    assert classes(x * 1.e-9).tolist() == [0, 1, 2, 3]


def test_ties_count_as_neither_double_win_nor_double_loss():
    w, p = result(np.array([[3, 1, 1, 0], [0, 1, 0, 1], [2, 2, 0, 1]]))
    assert w.tolist() == [1, 0, 0]
    assert p.tolist() == [1, -1, 0]


def test_fixed_actions_respect_inactive_and_excluded_products():
    from scipy.sparse import csr_matrix

    d = csr_matrix(np.ones((4, 2)))
    x, idle = restore(d, np.array([0, 2, 3]), np.array([-2, 0, 1]))
    assert x.toarray().tolist() == [[1., .75], [1., 1.], [1., 1.], [1.25, 1.]]
    assert idle.tolist() == [False, False, True, False]
    assert (d.data == 1.).all()
