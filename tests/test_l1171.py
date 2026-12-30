"""Tests for document-only choice imitation."""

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

from l1171_slotchoice import corpus, encode, features, fit, objective, permute, predict


def example():
    m = csr_matrix([[.25, 0., .5], [.75, .5, .25], [.125, .25, 0.]])
    f = corpus(m, m, np.array([[0, 0], [1, 1]]))
    ids = np.arange(3)
    block, atom, w, norm = features(m, ids, f)
    return m, f, ids, block, norm


def test_choice_derivative_and_fit():
    _, _, _, block, _ = example()
    rank, sign = np.array([1, 0, 0]), np.array([1, -1, 0])
    b = np.linspace(-.2, .2, block[0].shape[1] * 2)
    loss, grad = objective(b, block, rank, sign)
    for step, derivative in zip(np.eye(len(b)) * 1.e-6, grad):
        diff = objective(b + step, block, rank, sign)[0] - objective(b - step, block, rank, sign)[0]
        assert abs(derivative - diff / 2.e-6) < 1.e-7
    _, stats = fit(block, rank, sign)
    assert stats['loss'] < loss


def test_multiplicity_and_single_item_independence():
    doc, f, ids, block, norm = example()
    beta = np.zeros((block[0].shape[1], 2))
    assert not predict(block, beta)[2].any()
    beta[0, 0] = 2.
    a, n = encode(doc, ids, f, norm, beta, beta)
    b, _ = encode(doc, ids[1:2], f, norm, beta, beta)
    assert n['choice'] == [3, 3]
    assert a['choice'][0, 2] == .625
    assert a['flip_choice'][0, 2] == .375
    for k in a:
        np.testing.assert_array_equal(a[k][1].toarray(), b[k][1].toarray())


def test_scramble_preserves_action_counts_and_legal_widths():
    width = np.arange(1, 32)
    signs = (width % 3) - 1
    rank, other = permute(width, width - 1, signs, np.random.default_rng(42))
    assert (rank < width).all()
    np.testing.assert_array_equal(np.sort(other), np.sort(signs))
    assert (rank[other == 0] == 0).all()
