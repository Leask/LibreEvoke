"""Tests for common-shift feasibility and joint witnesses."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1167_offsetgraph import analyze, bounds, graph, witness


def test_duplicates_paths_and_strictness():
    edges = np.array([[0, 1], [0, 1], [0, 2], [2, 1], [3, 4]])
    g = graph(edges, np.array([5., 4., 1., 1., 3.]), 6)
    src, dst = np.array([0, 0, 0, 0, 3]), np.array([1, 1, 1, 1, 4])
    need = np.array([1., 2., 3., 5., 1.])
    ok, dist, counts = bounds(g, src, dst, need)
    assert counts == dict(feasible=2, border=1, path=1, direct=1)
    offset, chosen = witness(g, src, dst, need, dist, ok)
    assert chosen.tolist() == [0, 4] and offset[-1] == 0.
    assert offset[1] > 1. and offset[4] > 1.
    np.testing.assert_array_equal(dist, [2., 2., 2., 2., 3.])


def test_same_opposing_win_blocked_by_ordinary_comparison():
    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0], [2, 1], [2, 0]])
    scores = np.array([1., 0., 0., .5, 0., .25])
    rows = dict(dual=np.arange(4)[None], agree=np.empty((0, 4), dtype=int), ordinary=np.array([[5, 4]]))
    r = analyze(keys, scores, rows, 2)
    assert r['isolated'] == 1 and r['protection']['dual']['feasible'] == 1
    assert r['protection']['ordinary']['direct'] == 1 and r['gain']['dual'] == 0
    scores[5] = 2.
    assert analyze(keys, scores, rows, 2)['gain']['dual'] == 1


def test_no_isolated_rescue():
    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    rows = dict(dual=np.arange(4)[None], agree=np.empty((0, 4), dtype=int), ordinary=np.array([[0, 1]]))
    assert analyze(keys, np.array([1., 0., 0., 2.]), rows, 2)['targeted'] == 0
