"""Synthetic intent checks."""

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

from l144_synthesis import SKETCHES, compile_codes


def test_shared_code_stays_and_query_weight_moves():
    q = sparse.csr_matrix([[3., 1., 1., 1.], [3., 1., 1., 1.], [1., 3., 1., 1.]])
    bank = {k: q for k in SKETCHES}
    d = sparse.csr_matrix(np.ones((3, 4)))
    models, acts = compile_codes(bank, d, np.array([1, 0, 0]), 1)
    assert acts['learned'] == 1
    x = models['learned'].toarray()
    assert x[2, 1] > x[2, 0]
    assert np.all(x[:2] == 1.)
    assert (x.sum(1) == 4.).all()


def test_absent_coordinates_cannot_create_new_postings():
    q = sparse.csr_matrix([[0., 1., 0.], [0., 0., 1.]])
    d = sparse.csr_matrix([[1., 0., 0.], [1., 0., 0.]])
    bank = {k: q for k in SKETCHES}
    models, acts = compile_codes(bank, d, np.array([1, 0]), 3)
    assert acts['learned'] == 0
    assert (models['learned'] != d).nnz == 0
