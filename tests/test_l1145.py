"""Check exact event updates and minimum conflict certificates."""

from fractions import Fraction
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1145_feasible import certificate, integer_weights, measure, sweep


def test_simultaneous_zero_and_fixed_ties():
    rows = np.arange(16).reshape(-1, 4)
    s = np.array([1, 0, 1, 0, 0, 0, 1, 0, 3, 0, 0, 0, -1, 0, -1, 0])
    t = np.array([-1, 0, -1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0])
    col = [[(0, 0, 1), (1, 1, 1)] for _ in rows]
    results = list(sweep(rows, s, t, [Fraction(1)] * 4, col, [1, 0]))
    assert [x[0] for x in results] == [0, 0, 1, 1]
    assert [x[2] for x in results] == [(1, 0), (2, 1), (1, 1), (2, 1)]


def test_every_region_by_scalar_evaluation():
    rng = np.random.default_rng(145)
    rows = np.arange(128).reshape(-1, 4)
    x, y = [rng.integers(-6, 7, size=128) for _ in range(2)]
    factors = [Fraction(1 + i % 4, 2) for i in range(len(rows))]
    col = [[(0, 0, 1), (1, 1, 1)] for _ in rows]
    initial = [sum(v) for v in measure(x, rows)]
    events = list(sweep(rows, x, y, factors, col, initial))
    for j, (t, point, values) in enumerate(events):
        if not point:
            t = (t + events[j + 1][0]) / 2 if j + 1 < len(events) else t + 1
        scores = np.array([int(u) + t * factors[i // 4] * int(v)
                           for i, (u, v) in enumerate(zip(x, y, strict=True))])
        assert values == tuple(sum(v) for v in measure(scores, rows))


def test_min_conflict():
    labels = ['all/dual/W', 'all/agree/W', 'outside/dual/W', 'outside/agree/W']
    flags = [[True, False, False, False], [False, True, False, False]]
    result = certificate(labels, flags)
    assert result['conflicts'] == labels[:2] and not result['feasible']
    assert certificate(labels, flags + [[False] * 4])['points'] == 1


def test_nonuniform_groups():
    group = np.array([0, 0, 1, 2, 2, 2])
    links = np.array([0, 0, 1])
    w = list(integer_weights(group, links))
    assert w[0] == ([1] * 6, 1)
    assert w[1] == ([3, 3, 6, 2, 2, 2], 18)
    assert w[2] == ([3, 3, 6, 4, 4, 4], 24)
