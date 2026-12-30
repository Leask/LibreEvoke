"""Tests for ordinary flip attribution."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1176_lossmass import account, analyze, concentration


def test_both_orders_and_unchanged_rollback():
    before = np.array([[2., 1.], [2., 1.], [1., 2.], [1., 2.]])
    after = np.array([[1., 2.], [2., 2.], [2., 1.], [3., 4.]])
    change, back, credit = account(before, after)
    assert change.tolist() == [-1, -1, 1, 0]
    assert credit.tolist() == [[-.5, -.5], [0., -1.], [.5, .5], [0., 0.]]
    assert back[-1].tolist() == [0, 1]


def test_repeated_item_and_incident_gain():
    keys = np.array([[0, 0], [0, 1], [1, 0], [1, 2], [2, 3], [2, 0]])
    scores = dict(live=np.array([1., 0., 1., 0., 0., 1.]), effect=np.array([0., 0., 0., 0., 0., -1.]))
    r = analyze(keys, np.arange(6).reshape(3, 2), scores)
    assert r['item']['share'] == 1. and r['key']['share'] == .5
    assert r['rollback'] == 1 and r['lost'] == 2
    assert concentration(np.array([], int), np.array([]))['n'] == 0
