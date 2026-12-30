"""Check balanced directions and decision rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1235_splitfield import ARMS, NULL, balance, judgments


def test_equal_direction_ignores_scale_and_offset():
    v = np.array([[1., 0., -1.]])
    u = np.array([[1., -2., 1.]])
    z = balance(7 * v + 5, 3 * u - 8)
    assert np.allclose(z, balance(v, u))
    assert np.allclose(z @ v.T / np.linalg.norm(v), z @ u.T / np.linalg.norm(u))
    assert np.allclose(z.sum(), 0.)


def test_empty_and_direct_conflict():
    z = np.array([[1., 2., -3.]])
    assert np.allclose(balance(z, -2 * z), -z)
    assert np.allclose(balance(z, z * 0), z / np.linalg.norm(z))


def test_must_prevent_losses_and_beat_matched_splits():
    s = {k: dict(wins=10, net=4, private=22) for k in ARMS}
    s['balanced'].update(wins=13, net=7)
    assert not judgments(s)['passed']
    s['balanced']['net'] += 1
    assert judgments(s)['passed']
    s[NULL[0]]['wins'] = 13
    assert judgments(s)['passed']
    s[NULL[1]]['wins'] = 13
    assert not judgments(s)['ranking']
    s['pooled']['private'] += 1
    assert not judgments(s)['retained']
