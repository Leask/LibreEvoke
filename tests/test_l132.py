"""Private anchor checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l132_anchor import anchors, directions, project, roles


def test_primary_choice_and_duplicates():
    pairs = np.array([[0, 1], [0, 2], [0, 1], [3, 4]])
    p, neg, _ = anchors(pairs, np.arange(5.), -np.arange(5.))
    assert p.tolist() == [0]
    assert neg['learned'].tolist() == [2]
    assert neg['student'].tolist() == [1]


def test_every_dual_family_excluded():
    family = np.arange(101) // 2
    ordinary = np.arange(100).reshape(-1, 2)
    train, held = roles(family, np.array([[0, 2, 4, 6]]), ordinary)
    assert not (train[:4] | held[:4]).any()
    assert train.any() and held.any() and not (train & held).any()


def test_unused_query_cannot_move():
    pairs = np.array([[0, 1], [0, 2]])
    x = np.array([[2., 1.], [0., 1.], [.5, 1.]])
    value, active, _ = directions(pairs, np.arange(3.), -np.arange(3.), np.zeros(3, int), x, 2)
    assert active.tolist() == [True, False]
    assert np.array_equal(value['learned'], -value['inverse'])
    assert np.allclose(value['all'][0], [1.75, 0.])


def test_sparse_active_slots():
    from scipy import sparse

    docs = sparse.csr_matrix([[1., 0., 3.], [4., 5., 0.]])
    slot = np.array([[0, 2], [1, 2], [0, 1]])
    out = project(docs, np.array([0, 1, 0]), slot)
    assert out.tolist() == [[1., 3.], [5., 0.], [1., 0.]]
