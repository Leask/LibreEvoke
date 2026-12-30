"""Check label interventions, finite replay and reference quantiles."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1232_labeldelta import DRAWS, responses, signs, summarize, totals


def test_source_corrections_and_native_ties():
    raw = np.tile([[1., -1.], [0., 0.], [-2., 0.], [1., 2.]], (32, 1))
    y = np.repeat([1, -1], 64)
    f, bins = signs(raw, y)
    assert len(f) == DRAWS + 2 and (f[0] == 1).all()
    assert f[1, :4].tolist() == [1, 1, -1, -1]
    assert np.unique(f[2:], axis=0).shape[0] > 1
    for b in range(8):
        flags = f[:, bins == b]
        assert np.all((flags[2:] != flags[1]).sum(1) == (flags[1] != 1).sum())


def test_replay_when_repeated():
    p = np.array([.125, -.125, 0., 0.])
    x = np.array([[2., -3., 0., -1.]] * 2)
    assert np.array_equal(responses(p, np.ones(4), x, p), np.stack([p, p]))


def test_joint_and_private_ties():
    m = np.ones((3, 2, 2, 3))
    m[1, 0, :, 0] = -1.
    m[2, 0, 1, 0] = 0.
    m[2, 1, :, 1:] = -1.
    assert totals(m).tolist() == [[1, 0, 12], [3, 3, 8]]


def test_inclusive_tail_and_retention():
    v = np.repeat(np.arange(127)[:, None], 3, axis=1)
    rows = np.vstack([[121, 121, 1], [120, 120, 1], v])
    metrics, passed = summarize(rows)
    assert passed and metrics['wins']['q95'] == 120 and metrics['net']['tail'] == 6
    rows[0, 2] = 0
    assert not summarize(rows)[1]
