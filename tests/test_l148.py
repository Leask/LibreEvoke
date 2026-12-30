"""Shared preference checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l148_agreement import cases, partition, summarize


def test_agreements_and_others():
    peer = np.array([1, 0, 0])
    q = np.repeat([0, 1, 0, 2], 2)
    d = np.array([0, 1, 0, 1, 1, 2, 0, 1])
    ix = np.arange(8).reshape(-1, 2)
    sets, rows, flip = cases(peer, q, d, ix, ix.reshape(-1, 4))
    assert rows.tolist() == [[0, 1]]
    assert flip.tolist() == [True, False]
    x = partition(np.array([True, False, True, False]), np.ones(4, bool), sets)
    assert x == {'same': [2, 1, 0], 'other': [1, 0, 0], 'solo': [1, 1, 0]}
    with pytest.raises(ValueError, match='Unexcluded reversal'):
        cases(peer, q, d[[0, 1, 3, 2, 4, 5, 6, 7]], ix, ix.reshape(-1, 4))


def test_no_shared_dyads():
    s = summarize(np.empty((0, 2)), np.array([], int), np.array([], int))
    assert s['common'] == 0 and s['signed'] is None


def test_dyad_macro():
    s = summarize(np.array([[1, 1], [1, 1], [-1, -1], [1, -1]]),
                  np.array([0, 0, 1, 2]), np.array([0, 1]))
    assert s['joint'] == .5 and s['signed'] == 0.
