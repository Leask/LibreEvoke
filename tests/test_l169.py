"""Query side checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l156_response import hits
from l169_side import changes, query_terms


def test_term_lookup():
    q = csr_matrix([[1., 0., 3.], [0., 2., 1.]])
    d = csr_matrix([[2., 0., 1.], [4., 1., 0.], [2., 3., 5.]])
    pairs = np.array([[1, 2], [0, 0], [1, 0]])
    row, index, value = query_terms(q, np.arange(4), pairs, hits(q, d, pairs))
    assert sorted(zip(row, index, value)) == [(0, 2, 6.), (0, 3, 5.), (1, 0, 2.),
                                               (1, 1, 3.), (2, 3, 1.)]


def test_interaction():
    odd = np.array([1., 0., 0., 1.])
    both = 1. - odd
    table = changes(odd, odd, odd, both, np.arange(4).reshape(2, 2))
    assert table['unique_gain'] == table['unique_loss'] == 1
    assert sum(table['counts']) == 2
