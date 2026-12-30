"""Question order, sparse scoring and support."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l1202_crosscodes import WIDTH, direction, inspect, slots, unpack


def test_no_winner_sorting():
    labels = {(1, 'a'): 'S', (1, 'b'): 'E', (2, 'a'): 'C', (2, 'b'): 'I'}
    assert direction([(1, 2, 'a', 'b'), (2, 1, 'a', 'b')], labels).tolist() == [-1, 1]


def test_strict_winners_and_exact_query_collapse():
    q = np.zeros((4, WIDTH))
    d = q.copy()
    q[:, :64] = 1.
    q[0, 1] = q[1, 2] = 2.
    d[[0, 2], 1] = 1.
    d[[1, 3], 2] = 1.
    qi, qw = slots(sparse.csr_matrix(q), 64)
    di, dw = slots(sparse.csr_matrix(d), 384)
    x = dict(qi=qi, qw=qw, di=di, dw=dw, orientation=np.array([1, 1]))
    stats = inspect(x)
    assert stats['wins'] == stats['usable'] == stats['qsame'] == 1
    assert not stats['passed']
    assert inspect(dict(x, orientation=-x['orientation']))['lost'] == 1


def test_short_documents_use_zero_padding_only():
    ids = np.array([[7, -1]])
    assert unpack(ids, np.array([[.5, 0.]])).nnz == 1
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        unpack(ids, np.array([[.5, 1.]]))
