"""Origin mapping checks."""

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

from l153_locator import align, locate, stats


def test_offsets_and_cue():
    x = locate('A B,C for A', 2, [(0, 0), (0, 2), (1, 3), (5, 6), (4, 7), (7, 11), (11, 13)])
    assert x.tolist() == [3, 3, 0, 3, 3, 1, 2]


def test_unknown_when_another_document_has_same_atom():
    d = csr_matrix([[1., 1., 0.], [0., 1., 2.]])
    y = csr_matrix([[0., 1., 2.], [1., 1., 0.]])
    x = align(d, y, np.array([1, 2, 0, 3]))
    assert x.tolist() == [4, 1, 3, 4]
    assert not stats(d, x)['eligible']


def test_mass_not_token_fraction():
    d = csr_matrix([[100., 1., 1.]])
    assert stats(d, np.array([0, 2, 2]))['eligible']
    assert not stats(d, np.array([3, 0, 2]))['eligible']
