"""Tests for discrete policy averages."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l1158_attribution import ARMS, decompose, expected, pooled, traffic


def test_two_intents_match_exhaustive_pairs():
    owner = np.array([0, 0, 1, 1])
    scores = np.array([1., 2., 0., -1.])
    swapped = np.zeros((4, 64))
    swapped[0] = np.arange(64) - 16
    swapped[2] = 32 - np.arange(64)
    rows = np.arange(4)[None]
    table = expected(owner, scores, swapped, rows, np.array([40, 12]),
                     np.zeros(4, dtype=int), np.array([0]))
    a = swapped[0, :, None]
    b = swapped[2, None, :]
    w = np.mean((a > 0.) & (b > 0.))
    p = w - np.mean((a < 0.) & (b < 0.))
    assert [v[0] for v in table['arms']['uniform']] == [w, p]
    assert table['arms']['outgoing'][0][0] == 1.
    assert table['arms']['incoming'][0][0] == .625 * .5
    attr = decompose(table)
    original = sum(np.array(attr[k]) for k in ('common', 'incoming', 'outgoing'))
    assert original[0, 0] == original[1, 0] == 1.


def test_no_action_and_pooling():
    scores = np.array([1., 2., 0., -1.])
    t = expected(np.array([0, 0, 1, 1]), scores, np.zeros((4, 64)),
                 np.arange(4).reshape(2, 2), np.array([-1, -1]),
                 np.array([0, 0, 1, 1]), np.array([0, 1]))
    for key in ARMS:
        assert pooled([t, t])['arms'][key][0] == [2., .5, .5]


def test_posting_costs_include_staying():
    q = sparse.csr_matrix(np.ones((2, 64)))
    cols = np.tile(np.arange(56, 72), (2, 1))
    cost = traffic(q, cols, np.array([7, -1]), np.arange(2), np.arange(72))
    assert cost['update'] - cost['live'] == 15.
    assert cost['nearest'] - cost['live'] == 1.
    assert cost['uniform'] - cost['live'] == 8.
