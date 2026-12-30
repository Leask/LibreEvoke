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

from l1192_weaksource import gradients, minimum_gain, votes


def test_gradient_mirrors_the_same_product_order_on_each_query():
    from scipy.sparse import csr_matrix

    doc = csr_matrix(np.array([[1., 3.], [3., 1.]]))
    q = csr_matrix(np.eye(2))
    state = np.arange(4), np.array([0, 0, 1, 1]), np.tile(np.eye(2), (2, 1))
    keys = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    packed = np.arange(4)[None, :]
    weight = np.array([.25, .75, .75, .25])
    mask = np.ones(4, bool)
    a, b = gradients(keys, q, doc, packed, state, weight, mask)
    assert np.allclose(a, [[-1., 1.]] / np.sqrt(2.))
    assert np.allclose(a, b)
    u, v = gradients(keys, q, doc, packed[:, [1, 0, 3, 2]], state, weight, mask)
    assert np.allclose(u, -a) and np.allclose(v, -b)
    mask[::2] = False
    s, t = gradients(keys, q, doc, packed, state, weight, mask)
    assert not s.any() and np.allclose(t, b)


def test_leave_link_out_with_unequal_source_counts():
    x = np.eye(2)
    source = np.array([5, 5, 6])
    target = np.array([5, 7])
    values = np.array([[1., 2.], [3., 8.], [9., 1.]])
    assert votes(x, target, values, source).tolist() == [[0., 9.], [5., 1.]]


def test_relative_worst_after_link_deletion_uses_paired_predictions():
    sign = np.array([1, 1, -1])
    new, old = np.array([1, 0, 1]), np.array([-1, 1, 1])
    assert minimum_gain(sign, new, old, np.arange(3), np.ones(3)) == -.25
