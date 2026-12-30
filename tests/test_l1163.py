"""Tests for crossed sparse and dense geometries."""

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

from l1162_pairkernel import rectangles
from l1163_crossspace import dense_directions, normalize, sparse_directions, study


def test_crossspace_agreement():
    docs = np.eye(3)
    q = np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    keys = np.array([[1, 0], [1, 1], [0, 1], [0, 0], [2, 1], [2, 2], [3, 2], [3, 1]])
    rows = np.arange(8).reshape(2, 4)
    pairs, _, diff, _ = rectangles(keys, rows, np.array([1, 1, 2, 2]), csr_matrix(docs))
    dx, dy = dense_directions(keys, rows, pairs, [q, docs])
    sx, sy = sparse_directions(csr_matrix(q), pairs, diff)
    np.testing.assert_allclose(dx, sx.toarray())
    np.testing.assert_allclose(dy, sy.toarray())


def test_identical_spaces_and_rotation():
    rng = np.random.default_rng(100)
    x = normalize(rng.normal(size=(12, 10)))
    groups = np.repeat(np.arange(6), 2)
    sparse = (csr_matrix(x), csr_matrix(x))
    report, _ = study(sparse, (x, -x), groups, 0)
    assert np.isclose(report['localS']['alignment'], 1.)
    assert np.isclose(report['localD']['alignment'], -1.)
    for name in ['SS', 'DD', 'SD', 'DS']:
        assert np.isclose(report[name]['alignment'], 1.)
    assert np.isclose(report['DD-SS']['alignment'], 0.)
