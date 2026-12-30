"""Tests for finite and joint posting moves."""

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

from l1170_slotpack import edit, pack, replace, tally


def test_stationary_endpoints_and_multiple_uses():
    a = (0, 3, 1, .25)
    b = (1, 4, -1, -.25)
    c = (3, 4, 1, .25)
    entries = [(b, 2, 2), (a, 1, 0), (a, 2, 1), (c, 0, 3), (c, 2, 4)]
    for items in (entries, entries[::-1]):
        actions, cert = pack(items)
        assert actions == [a, c]
        assert cert.tolist() == [0, 1, 4]


def test_control_matches_direction_but_not_protected_slot():
    mat = csr_matrix([[2., 1.], [3., 4.]])
    moves = [(0, 1, 1, .25), (1, 0, -1, -.75)]
    other = replace(mat, moves, np.ones(2))
    np.testing.assert_array_equal(edit(mat, other).toarray(), [[2.5, 1.], [3., 3.]])
    np.testing.assert_array_equal(mat.toarray(), [[2., 1.], [3., 4.]])
    assert replace(mat, moves, np.array([0., 1.]))[0] == moves[0]


def test_tally_accounts_for_loss_of_single_side():
    tasks = dict(dual=np.arange(8).reshape(2, 4), ordinary=np.array([[1, 0]]))
    before = np.array([0, 0, 1, 0, 0, 1, 1, 0])
    after = np.array([1, 0, 1, 0, 0, 1, 0, 0])
    result = tally(tasks, before, after, np.array([0]))
    assert result['broken'] == result['net'] == 1
