"""Tests for constrained selection."""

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

from l1157_slotonly import apply, displace, propose, restore


def test_original_strengths_and_crossing():
    x = np.tile(np.arange(72., 0., -1.), (3, 1))
    cols = np.tile(np.arange(56, 72), (3, 1))
    a = x[:, 56:].copy()
    a[-1] = 0.
    x[:, 64:] = 0.
    q = sparse.csr_matrix(x)
    shifted = a.copy()
    shifted[0, 8:10] = 20.
    shifted[0, 6:8] = 0.
    shifted[1, 8] = shifted[1, 7]
    shifted[2, 8] = 1.
    action = propose(a, shifted)
    assert [t.tolist() for t in action] == [[0], [7], [8]]
    new = apply(q, cols, a, action)
    assert new[0, 64] == 8. and new[0, 63] == 0.
    assert (q[1:] != new[1:]).nnz == 0
    multi = propose(a, shifted, True)
    assert [t.tolist() for t in multi] == [[0, 0], [7, 6], [8, 9]]
    assert apply(q, cols, a, multi)[0, 65] == 7.
    i, u, v = displace(action, 3)
    assert i.tolist() == [0] and 0 <= u[0] < 7 and 8 < v[0] < 16


def test_restored_step():
    info = dict(mean=[1., 2.], rms=2.)
    x = np.array([[1., 4.], [101., 2.]])
    out = restore(x, np.eye(2), info)
    np.testing.assert_allclose(out, [[0., .01], [.03, 0.]])
