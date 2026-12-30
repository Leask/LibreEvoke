"""Check frozen support and oracle ordering."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1230_chosenreach import better, count, rearrange


def test_do_not_use_inactive_best_slot():
    step = np.array([.125, -.125, 0., 0.])
    gap = np.array([1., 2., -7., 9.])
    moves = rearrange(np.ones(4), step, gap)
    assert not moves[:, 2:].any()
    assert (moves @ gap).max() == .125


def test_strict_zero_and_repair():
    base = np.array([True, False, False, False])
    m = np.array([[0., 1.], [1., 1.], [-1., 0.], [-1., -1.]])
    assert count(m, base) == dict(wins=1, net=0, repairs=1, loss=1)


def test_require_strict_w_and_p():
    row = dict(full=dict(chosen=dict(wins=4, net=1)), shuffled=dict(chosen=dict(wins=2, net=1)))
    assert not better(row)
    row['shuffled']['chosen']['net'] = 0
    assert better(row)
