"""Test fixed market controls and attainable margin fractions."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1259_marketcurve import gate, normalized


def test_scale_and_zero():
    diff = np.array([[4., 2.], [3., 3.]])
    steps = np.array([[1., -1.], [2., -2.]])
    np.testing.assert_array_equal(normalized(diff, np.array([2., 0.]), steps), [1., 0.])
    np.testing.assert_array_equal(normalized(diff, np.array([4., 0.]), -steps), [-.5, 0.])


def test_local_gate_requires_cross_and_growth():
    a = dict(wins=4, net=3, private=9)
    b = dict(wins=3, net=1, private=9)
    local = dict(context=a, base=b, raw=b)
    weaker = dict(context=b)
    assert all(gate(local, weaker, weaker).values())
    assert not gate(local, local, weaker)['wins']
    assert not gate(local, weaker, local)['net']
    assert not gate(local, dict(context=dict(b, private=10)), weaker)['private']
