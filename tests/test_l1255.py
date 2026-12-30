"""Test held covariance, isolated selection and refusal of ties."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csc_matrix

from l1255_coact import bases, covariance, replication, strongest, summarize


def test_centering_keeps_absent_items():
    v = np.array([[0., 0., 1.], [2., 3., 0.], [0., 0., 0.]])
    ids = [2, 0]
    np.testing.assert_allclose(covariance(csc_matrix(v), ids), np.cov(v[:, ids].T, bias=True))


def test_held_sign_and_no_diagonal_credit():
    rng = np.random.default_rng(432)
    x = rng.normal(size=(64, 10))
    v = rng.normal(size=(100, 64))
    m = v.T @ v
    u, _ = bases(x - x.mean(0), m, 0, 0)
    b = np.stack([u, u])
    a = replication(np.stack([m, m]), b)
    flip = replication(np.stack([m, 2 * np.diag(np.diag(m)) - m]), b)
    assert (a > 0.).all() and np.allclose(a, -flip)
    assert not replication(np.stack([m, np.eye(64)]), b).any()


def test_degenerate_cutoff_and_both_directions():
    with pytest.raises(ValueError):
        strongest(np.eye(64), np.eye(64))
    saved = dict(score=np.zeros((4, 2, 4)), overlap=np.zeros((4, 4)), gap=np.ones((4, 2, 2)))
    saved['score'][:, :, 0] = 1.
    saved['overlap'][:, 0] = .8
    assert summarize(saved)['passed']
    saved['score'][:, 1, 1] = 1.
    assert not summarize(saved)['passed']
