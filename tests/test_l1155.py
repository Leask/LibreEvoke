"""Verify finite exchange targets and differential."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l1155_finiteband import band, best, compare, hypothetical, labels, shuffle


def test_finite_targets_account_for_other_intent():
    owner = np.array([0, 0, 1, 1, 2, 2])
    scores = np.array([0., 1., 1., 0., 1., 0.])
    changed = np.repeat(scores[:, None], 64, axis=1)
    changed[0, 0] = 2.
    changed[2, 1] = -1.
    changed[4:] = np.nan
    w = np.ones((1, 2))
    single = (np.array([[0]]), np.array([[1]]), w)
    both = (np.array([[0, 2]]), np.array([[1, 3]]), w)
    gain = labels(owner, scores, changed, [single, both, both], 3)
    assert gain[0, 0, 0] == 1.
    assert gain[1, 0, 1] == -.25
    assert not gain[2].any() and np.count_nonzero(gain) == 2
    np.testing.assert_array_equal(np.sort(shuffle(gain).reshape(3, -1)),
                                  np.sort(gain.reshape(3, -1)))


def test_force_finite_difference_with_fixed_temperature():
    rng = np.random.default_rng(15)
    a = np.tile(np.arange(16., 0., -1.), (3, 1))
    u = rng.normal(size=(3, 8, 8))
    derivative, _ = compare(a, u)
    direction = rng.normal(size=a.shape)
    hi = compare(a, u, a + 1.e-6 * direction)[1]
    lo = compare(a, u, a - 1.e-6 * direction)[1]
    assert np.isclose((hi - lo) / 2.e-6, (direction * derivative).sum())
    np.testing.assert_allclose(derivative.sum(1), 0., atol=1.e-12)


def test_entering_document_contribution_and_no_action():
    x = np.ones((2, 72))
    x[1, 64:] = 0.
    cols, a = band(x)
    np.testing.assert_array_equal(cols[0], np.arange(56, 72))
    assert not a[1].any()
    q = sparse.csr_matrix(np.column_stack([np.ones((2, 64)), np.zeros((2, 8))]))
    mat = sparse.csr_matrix(np.arange(72, dtype=float)[None])
    keys = np.array([[0, 0], [1, 0]])
    base = np.repeat(float(np.arange(64).sum()), 2)
    scores = hypothetical(keys, mat, cols, a, base, np.zeros(2), np.ones(2, dtype=bool))
    assert scores[0, 7] == base[0] + 15.
    assert (scores[1] == base[1]).all()
    gain = np.zeros((2, 8, 8))
    gain[0, 0, 7] = .5
    chosen, rows, action = best(q, cols, a, gain)
    assert rows.tolist() == [0] and action.tolist() == [7]
    assert chosen.multiply(mat).sum() == base.sum() + 15.
