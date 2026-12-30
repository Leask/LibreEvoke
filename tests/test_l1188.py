"""Tests for TRAIN-only robust residual opportunities."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1188_headroom import opportunities, protect


def test_unilateral_tie_and_joint_conflict_are_different():
    groups = dict(ordinary=np.array([[0, 1], [2, 3], [4, 5]]))
    owner = np.arange(6)
    old = np.array([3., 1., 3., 1., 3., 1.])
    new = np.array([1., 2., 2., 2., 4., 2.])
    valid, banned, broken = protect(groups, owner, old, new, np.ones(6, bool))
    assert banned == 1 and broken == 0
    assert valid.tolist() == [False, True, False, False, True, True]


def test_opponent_can_cancel_a_gain_or_make_it_joint_only():
    owner = np.tile([0, 1, 1, 0], 3) + np.repeat([0, 2, 4], 4)
    groups = dict(dual=np.arange(12).reshape(3, 4))
    old = np.tile([1., 2., 2., 1.], 3)
    new = np.array([3., 4., 2., 1., 2., 1., 2., 1., 4., 3., 2., 1.])
    r, positive, _ = opportunities(groups, owner, np.arange(3), old, new, np.ones(6, bool))
    assert r['ceiling'] == 3
    assert r['safe_won'] == 2 and r['verified'] == r['certified'] == 1
    assert np.flatnonzero(positive).tolist() == [4]


def test_collateral_ordinary_loss_blocks_opposing_repair():
    owner = np.array([0, 1, 1, 0, 2, 0])
    groups = dict(dual=np.array([[0, 1, 2, 3]]), ordinary=np.array([[4, 5]]))
    old = np.array([1., 2., 2., 1., 3., 2.])
    new = np.array([3., 2., 2., 1., 3., 3.])
    r, positive, _ = opportunities(groups, owner, np.array([1]), old, new, np.array([True, False, False]))
    assert r['ceiling'] == r['banned'] == 1
    assert not positive.any() and r['certified'] == 0 and not r['passed']
