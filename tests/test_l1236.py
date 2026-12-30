"""Check assignment certificates and decision rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1236_wrongreach import certificate, summarize


def test_profitable_cycle_and_forbidden_swap():
    d = np.array([-1., 1., 0.])
    steps = np.array([1., -1., 0.])
    with pytest.raises(ValueError, match='cycle'):
        certificate(steps, d, np.ones(3), 1.)
    certificate(-steps, d, np.ones(3), 1.)
    certificate(np.array([1., 0., -1.]), np.array([1., 2., 0.]), np.array([1., 0., 1.]), 1.)


def test_recovery_is_not_dual_victory():
    before = np.array([[-2., -2.], [3., -1.]])
    bounds = np.stack([before + 3., before - 3.], axis=2)
    move = before + np.array([[3., 0.], [0., -2.]])
    s = summarize(before, bounds, {'correction': move})
    neg = s['negative']['correction']
    assert neg['actual']['rescue'] == 1 and neg['actual']['add'] == 0
    assert neg['fair']['rescue'] == .5
    assert s['positive']['correction']['best']['add'] == 1
    assert not s['little_sign']
