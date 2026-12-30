"""Tests for conditional set loss and fixed sign inference."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1184_setchoice import design, labels, objective, predict, train


def small():
    x = np.random.default_rng(49).normal(size=(5, 4))
    return x, np.array([0, 3]), np.array([0, 0, 0, 1, 1]), np.array([3, 2])


@pytest.mark.parametrize('uniform', [True, False])
def test_gradient(uniform):
    block = small()
    mask = np.array([True, True, False, False, True])
    args = block, mask, uniform, 2
    v = np.arange(4) * .4
    _, g = objective(v, *args)
    dx = np.eye(4) * 1.e-6
    actual = [(objective(v + d, *args)[0] - objective(v - d, *args)[0]) / 2.e-6 for d in dx]
    np.testing.assert_allclose(g, actual, atol=1.e-8)


def test_singleton_and_fixed_sign():
    block = small()
    sign = np.array([-1, 1])
    mask = np.array([True, False, False, False, True])
    a = train(block, sign, mask, True)[0]
    b = train(block, sign, mask, False)[0]
    np.testing.assert_allclose(a, b, atol=1.e-8)
    assert predict(block, sign, a).tolist() == [0, 4]


def test_reordered_sparse_submatrix_and_set_membership():
    doc = csr_matrix([[1., 2., 0.], [3., 0., 0.], [1., 4., 2.]])
    peak = np.array([True, True, True, True, False, True])
    token = np.array([0, 1, 2, 3, 4, 4])
    h = np.eye(5)
    ids = np.array([2, 0])
    block, atom, _ = design(doc, peak, token, h, ids, np.ones((3, 3)))
    assert atom.tolist() == [2, 0, 1, 0]
    np.testing.assert_array_equal(block[0][:, -5:], h[[4, 3, 1, 0]])
    safe = {0: [(0, 1)], 2: [(2, 0), (2, 2)]}
    masks = labels(block, ids, atom, np.array([0, 1]), safe, 19)
    assert masks['set_value'].tolist() == [True, True, True, False]
    assert masks['single'].tolist() == [False, True, True, False]
    assert np.add.reduceat(masks['random_set'], block[1]).tolist() == [2, 1]
