"""Tests for set-valued signed atom credit."""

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

from l1177_atomcredit import bounds, identify


def test_multiple_candidate_ids_are_not_counted_as_certain():
    cand = np.array([[0, 1, 1], [0, 2, 2], [1, 2, 2], [2, 4, 0]])
    r = bounds(cand, np.array([3., 1., 0.]), np.array([7., 5., 3.]), 4)
    assert [r['lower'], r['upper'], r['unknown']] == [5., 12., 7.]
    assert r['top']['items'] == 1 and r['top']['possible'] == 2
    assert r['top']['gain'] == 1. and r['top']['max_gain'] == 4.


def test_second_query_identifies_the_changed_posting():
    doc = csr_matrix([[1., 1.], [1., 1.], [1., 0.]])
    q = csr_matrix([[1., 1.], [0., 1.], [1., 0.]])
    keys = np.array([[0, 0], [1, 0], [0, 1], [2, 2]])
    take = np.array([True, True, True, False])
    base = np.array([2., 1., 2., 1.])
    shift = np.array([.25, 0., -.25, 0.])
    scores = dict(live=base, effect=base + shift, effect_reverse=base - shift)
    cand, stats = identify(q, doc, keys, take, np.zeros(4), scores)
    assert stats == dict(visible=2, ambiguous=1, maximum=2)
    assert cand[:, :2].tolist() == [[0, 0], [1, 2], [1, 3]]
