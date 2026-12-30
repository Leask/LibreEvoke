"""Tests for weak ordinal training and grouped direction controls."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1193_devweak import choose, observe


def test_drop_whole_opposed_unit_even_with_weak_rows():
    y = [[2, 1, 1], [1, 2, 1]]
    stats, rows = choose(y)
    assert stats['opposed'] == stats['blocked'] == 1
    assert stats['weak'] == stats['removed'] == 2
    assert rows.shape == (0, 4)


def test_earliest_pair_and_orientation_with_padding():
    y = [[1, 1, 1], [0, 1, 2], [0, 3, -1], [0, 0, -1]]
    stats, rows = choose(y)
    assert stats['pairs'] == stats['weak'] == 4
    assert stats['selected'] == 2 and stats['strict_first'] == 1
    assert rows.tolist() == [[1, 0, 1, 0], [2, 3, 1, 0]]


def test_contrast_can_win_even_when_strict_loses_and_vice_versa():
    scores = np.array([[1, 2], [1, 4], [3, 2], [6, 2], [1, 1], [1, 1]])
    rows = np.array([[0, 1, 0, 1], [2, 3, 0, 1], [4, 5, 0, 1]])
    r = observe(scores, rows)
    assert r['contrast'] == r['strict'] == [1, 1, 1]
    assert r['same'] == [1, 0, 1]
