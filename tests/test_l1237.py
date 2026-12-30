"""Check local reassignment and decision rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1237_oneentry import openings, outcome


def test_each_allowed_slot_matches_exhaustive_assignment():
    from itertools import permutations

    step = np.array([-2., 1., 1., 0., 0., 0.])
    gap = np.array([3., 1., -1., 9., -9., 8.])
    cap = np.array([2., 2., 1., 2., 0., 1.])
    legal, values, pair = openings(step, gap, cap)
    assert legal.tolist() == [False, False, False, True, False, True]
    for j in range(len(step)):
        use = (step != 0.) | (np.arange(len(step)) == j)
        possible = (np.array(v) for v in permutations(step))
        best = max(abs(v @ gap) for v in possible if (abs(v) <= cap).all() and not v[~use].any())
        assert values[j] == best
    assert (pair @ gap).max() == values[0]


def test_count_each_rescue_once_and_allow_empty_cases():
    levels = np.array([[[-2., -2., 0., 1.], [-3., -1., 1., 2.]]])
    ok = np.ones((1, 2, 2), dtype=bool)
    values = np.array([[[0., -1.], [-1., 1.]]])
    s = outcome(levels, ok, values)
    assert s['hits'] == [0, 0, 1, 1] and s['random'] == .75
    assert s['relocation'] and s['enough'] and not s['selective']
    assert outcome(levels[:0], ok[:0], values[:0])['hits'] == [0] * 4
