"""Tests for independently encoded log odds."""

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
from l194_wordstate import align, inventory, pool


def test_translate_expanded_casefold_and_skip_ambiguous_spans():
    vocab = {'strasse': 2, 'rot': 5}
    offsets = [(0, 2), (2, 8), (9, 12), (5, 10), (13, 16)]
    title = 'Stra\u00dfe rot rot'
    got = align(title, 2, offsets, vocab, [5, 2])
    np.testing.assert_array_equal(got, [-1, 1, 0, -1, 0])


def test_unknown_is_not_assigned_to_another_word():
    offsets = [(0, 3), (3, 4), (4, 7)]
    assert align('one two', 0, offsets, {'one': 3}, [3]).tolist() == [0, -1, -1]


def test_pool_repeated_and_empty_slots():
    reps, n = pool(np.array([1, 1, -1, 0]), np.arange(8).reshape(4, 2), 3)
    np.testing.assert_array_equal(reps, [[6, 7], [1, 2], [0, 0]])
    assert n.tolist() == [1, 2, 0]


def test_repeated_query_hits_stay_on_the_same_slot():
    q = csr_matrix([[1., 0., 3.], [2., 1., 0.]])
    d = csr_matrix([[1., 1., 0.], [0., 0., 3.]])
    keys = np.array([[0, 1], [0, 0], [1, 0]])
    row, pos, term = inventory(q, d, keys, .5)
    np.testing.assert_allclose(np.bincount(row, d.data[pos] * term), [4.5, .5, 1.5])
