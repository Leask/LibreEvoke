"""Exhaust the finite contexts and check arm isolation."""

from itertools import combinations
from math import comb
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1220_pairnoise import grid
from l1300_thindcg import actions, discounts, promote, weights


def test_integral_matches_subsets():
    n = 8
    d, first, second = discounts(n)
    for i, j in combinations(range(n), 2):
        rest = sorted(set(range(n)) - {i, j})
        result = 0.
        for size in range(n - 1):
            mass = 1. / ((n - 1) * comb(n - 2, size))
            for keep in combinations(rest, size):
                a = sum(k < i for k in keep)
                b = 1 + sum(k < j for k in keep)
                result += mass * (d[a] - d[b])
        assert first[i] - second[j] == pytest.approx(result)


def test_late_ties():
    y = np.zeros(12, dtype=int)
    y[11] = 3
    out = weights(y, np.zeros((12, 4)), np.array([11]), np.array([10]))
    assert out[0, 0] > 0.
    assert out[1, 0] == 0.
    assert out[3, 0] == pytest.approx(out[0, 0])


def test_moves():
    ids = np.arange(64)[::-1]
    w = np.ones(64)
    raw = grid(ids[None], w[None], w[None, :, None])(np.ones(1))[0]
    docs = np.eye(4, 64)
    offsets = np.zeros((4, 4))
    for y in (np.ones(4, dtype=int), np.arange(4)):
        steps, pairs, tail = actions(ids, w, raw, docs, y, offsets)
        assert tail == 0
        assert np.array_equal(steps[5], -steps[0])
        if not pairs:
            assert (steps[:5] == raw).all()
        else:
            assert pairs == 6
            assert steps[0, 3] > steps[0, 0]


def test_retention():
    rec = dict(changed=[0, 1, 1, 1, 1, 1, 1, 1], bounds=[[.1, .2], [.1, .2]])
    rec['learned'] = {k: dict(accuracy=0., ndcg=float(k == 'pool')) for k in
                      ('pool', 'full', 'gain', 'rank', 'unit', 'reverse', 'raw', 'base')}
    assert promote(rec)
    rec['learned']['unit']['accuracy'] = .01
    assert not promote(rec)
