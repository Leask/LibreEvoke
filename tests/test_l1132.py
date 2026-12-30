"""Check bounded posting extraction and deterministic replay."""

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

from l1132_anchorbank import agreement, chunks, compact


def test_batches_not_reshuffled():
    s = ['ab', 'a', 'c', 'aaaa', 'd', 'e']
    assert [i.tolist() for i in chunks(s, 4)] == [[1, 2, 0, 3], [4, 5]]
    assert np.array_equal(next(chunks(s, 4)), next(chunks(s[:4], 4)))


def test_tie_and_rounding():
    x = compact(sparse.csr_matrix([[.1, .4, .4], [.5, .3, .9]]), 1)
    assert x.indices.tolist() == [1, 2]
    assert x.data[0] == np.float16(.4)


@pytest.mark.parametrize('value', [np.nan, -1., 0., 1.e-10])
def test_invalid(value):
    with pytest.raises(ValueError):
        compact(sparse.csr_matrix([[value]]), 1)


def test_overlap():
    x = sparse.csr_matrix([[1., 0., 1.], [1., 1., 0.]])
    assert agreement(x, x)['overlap'] == 1.
    y = sparse.csr_matrix([[1., 0., 0.], [0., 1., 0.]])
    assert agreement(x, y)['overlap'] == .5
