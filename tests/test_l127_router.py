"""Binary route and support checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse
from l127_router import alignment, axes, encode, learn, match, orientation, subset


def test_oriented_teacher_contrast_cancels_shared_advantage():
    m = np.array([[10., -8.], [-2., 1.], [2., -2.]])
    assert orientation(m).tolist() == [1., -1., 0.]
    assert np.array_equal(orientation(m), orientation(m + np.array([4., -4.])))


def test_rank_one_orientation():
    x = np.eye(2)
    u, v = axes(x, x, np.array([-2., 1.]))
    assert u[0] * v[0] < -.999


def test_no_dropped_postings_and_correct_collision():
    z = np.array([[1., 0.], [-1., 0.]])
    h = np.array([[0, 1], [1, 1], [2, 1], [3, 1]])
    e = np.tile([0, 1, 0, 1], (4, 1))
    rules = learn(z, z, e, np.arange(4), h, np.ones(4), 1)['learned']
    matrix = sparse.csr_matrix([[0., 2., .5], [1., 1., 0.]])
    q, _ = encode(matrix, z, rules, True)
    d, _ = encode(matrix, z, rules, False)
    assert matrix.nnz == q.nnz == d.nnz
    assert match(q, d, np.array([[0, 0], [0, 1], [1, 1]])).tolist() == [4.25, 0., 2.]
    assert alignment(z, z, e, h, rules) == dict(tested=4, correct=4, reverse=0)


def test_filter_reindexes_before_fit():
    h = np.array([[0, 1], [0, 4], [2, 7], [3, 8]])
    chosen = subset(h, np.array([False, True, True, False]))
    assert chosen.tolist() == [[1, 7]]
