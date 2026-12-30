"""Tests for token-constrained nomination."""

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

from l1181_tokenreach import ARMS, decision, masks, slots


def test_stable_mapping_and_ties():
    doc = csr_matrix([[2., 2., 4., 1.], [0., 1., 2., 3.]])
    token = np.array([0, 0, -1, 1, 2, 2, 2])
    r = masks(doc, token, np.array([0., 1., 0., 0.]))
    assert np.flatnonzero(r['peak']).tolist() == [0, 3, 6]
    assert np.flatnonzero(r['two']).tolist() == [0, 1, 3, 5, 6]
    assert np.flatnonzero(r['exposure']).tolist() == [1, 3, 4]
    a, b = np.array([0, 1, 0]), np.array([1, 1, 3])
    assert slots(doc, a, b).tolist() == [1, 4, 3]
    assert slots(doc, a[:0], b[:0]).size == 0


def test_route_requires_consistent_evidence():
    def make(counts):
        return dict(results={k: dict(isolated=v) for k, v in zip(ARMS, counts)})

    records = {0: make([20, 14, 4, 10, 6])}
    assert decision(records) == 'pair'
    records[1] = make([20, 14, 4, 8, 5])
    assert decision(records) == 'posting'
    records[2] = make([20, 14, 7, 10, 6])
    assert decision(records) == 'inconclusive'
    assert decision({0: make([20, 7, 4, 6, 4])}) == 'missing'
