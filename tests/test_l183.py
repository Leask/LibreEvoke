"""Rectangle construction and conditional KL checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.special import expit, rel_entr

from l183_conditional import coverage, decompose, rectangles


def test_join_by_item_not_sign():
    keys = np.array([[0, 4], [0, 3], [1, 3], [1, 4], [2, 4], [2, 3],
                     [3, 4], [3, 3]])
    groups = np.array([1] * 6 + [2, 2])
    keep = np.ones(len(groups), dtype=bool)
    a = np.array([6, 0, 2, 4])
    b = np.array([7, 1, 3, 5])
    args = keys, np.arange(5), groups, keep
    rows = rectangles(*args, a, b)
    assert len(rows) == 3
    np.testing.assert_array_equal(rows, rectangles(*args, b, a))
    assert coverage(rows, np.array([[0, 1, 2, 3]]), keys, groups)['covered'] == 1
    keep[4:6] = False
    assert len(rectangles(*args, a[:3], b[:3])) == 1
    with pytest.raises(Exception, match='Scope'):
        rectangles(*args, a, b)


def test_chain_rule():
    rng = np.random.default_rng(183)
    s, t = rng.normal(size=(2, 101, 2)) * 2.

    def joint(v):
        x, y = expit(v).T
        return np.c_[x * y, (1. - x) * (1. - y), x * (1. - y), (1. - x) * y]

    values = decompose(t, s)
    np.testing.assert_allclose(values[:, 0], rel_entr(joint(t), joint(s)).sum(1))
    np.testing.assert_allclose(values, decompose(-t, -s), atol=1.e-12)
    np.testing.assert_allclose(values, decompose(t[:, ::-1], s[:, ::-1]), atol=1.e-12)
    assert np.allclose(decompose(t, t), 0.)
    assert np.allclose(decompose(t, t + 1.)[:, 4], 0.)
    assert np.allclose(decompose(t, t + np.array([-1., 1.]))[:, 5], 0.)
