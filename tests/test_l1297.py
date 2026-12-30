"""Check strict endpoints, ties and protection without product data."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1297_rankwindow import HALF, LIMIT, average, pressure, rounding, window


def test_noop_constant_and_bounded_optima():
    m = np.array([[-.25, -.25]])
    w = np.ones(1)
    for sign in (-1., 1.):
        t, gain, point, _ = window(np.array([sign]), m, w)
        assert t == sign * LIMIT
        assert gain == point == 1.
    assert window(np.zeros(1), m, w)[:3] == [0., 0., 0.]
    assert window(w, -m, w)[:3] == [0., 0., 0.]


def test_brute_force_all_knots_including_ties():
    rng = np.random.default_rng(129701)
    for _ in range(40):
        m = rng.integers(-8, 9, size=(5, 4)) / 16.
        x = rng.integers(-3, 4, 5).astype(float)
        w = np.arange(1., 6.) / 15.
        events = [-LIMIT, 0., LIMIT]
        for z, v in zip(m, x, strict=True):
            if v:
                for b in z:
                    events.extend([-b / v - HALF, -b / v + HALF])
        best = max(average(t, x, m, w) for t in events if abs(t) <= LIMIT)
        t, gain, _, _ = window(x, m, w)
        base = w @ (m > 0.).mean(1)
        assert abs(best - base - gain) < 1.e-12
        assert abs(t) <= LIMIT
        if t:
            assert abs(average(t, x, m, w) - best) < 2.e-12


def test_pressure_scale_only():
    x = np.array([1., 2.])
    p = pressure(2. * x, x, x[:, None], np.array([.5, .5]), 1.)
    assert p['total'] == p['scale']
    assert p['alpha'] == 2. and p['residual'] == 0.


def test_rounding_and_empty_list():
    rows = dict(length=np.array([2, 2]), grade=np.array([1, 0, 0, 0]))
    raw = np.zeros((4, 6))
    raw[0, 0] = 1.
    r = rounding(rows, np.zeros((4, 4)), raw, .25, np.zeros(4))
    assert r['changed'] == r['lost'] == 4
    assert r['continuous'] == .5 and r['rounding'] == -.5
