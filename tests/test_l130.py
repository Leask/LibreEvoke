"""Field selection budget and title isolation checks."""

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
from l130_budget import METHODS, keep, learn, rewrite


def test_keep_fewer_than_cap():
    where = keep(np.array([0, 0, 2]), np.array([3, 2, 0]),
                 np.ones(3), np.array([1, 0, 1]))
    assert where.tolist() == [1, 2]


def test_no_held_title_training():
    m = sparse.csr_matrix([[1, 1], [1, 1], [1, 1]], dtype='i1')
    t = sparse.csr_matrix([[1., 0.], [1., 0.], [1., 1.]])
    a = learn(m, t, [0, 1])
    t.data[-2:] = 0.
    b = learn(m, t, [0, 1])
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert a[-1][1] > a[-1][17]


def test_budget_and_common_removals():
    m = sparse.csr_matrix(np.tile([1, 2, 4, 8] * 3, (4, 1)), dtype='i1')
    t = sparse.csr_matrix(np.tile([1.] * 9 + [0.] * 3, (4, 1)))
    fit = learn(m, t, [0, 1, 2])
    trial = dict(rewrite(m[3:], t[3:], fit, 42))
    assert trial['deleted'].nnz == 8
    for name in METHODS:
        out = trial[name]
        assert out.nnz == 9
        assert (out.multiply(t[3:]) != trial['deleted']).nnz == 0
