"""Check lexical gate alignment and matched identity control."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l196_scaleaudit import permutations, record, split


def test_both_orders():
    v = np.array([[3., 2.], [2., 7.], [4., 1.], [7., 5.]])
    parts = split(v)
    np.testing.assert_array_equal(parts['item'], [3., -1.5])
    np.testing.assert_array_equal(parts['common'], [1., 4.5])


def test_permutation_histograms():
    x = np.arange(9)
    length = np.array([1, 1, 2, 1, 3, 2, 2, 2, 4])
    for any_order, matched in permutations(x, length, 501):
        np.testing.assert_array_equal(np.sort(any_order), x)
        np.testing.assert_array_equal(np.sort(matched), x)
        np.testing.assert_array_equal(length[matched], length)


def test_strict_outcome_and_macro():
    score = np.array([1., 2., 3., 4.])
    rows = np.array([[3, 0, 1, 0], [0, 2, 1, 3], [1, 1, 0, 3]])
    np.testing.assert_allclose(record(score, rows, np.array([.5, .3, .2])), [1., 0., .5, .2])
