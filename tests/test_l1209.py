"""Exact query bounds and class-constrained matching."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from itertools import combinations

from l1209_supplyloss import maximum, reversals


def test_maximum_nonbipartite_and_disconnected():
    assert maximum([]) == 0
    edges = [(1, 2), (2, 3), (3, 1), (4, 5), (4, 6)]
    assert maximum(edges) == 2
    assert maximum(edges + [(3, 6)]) == 3


def test_exhaustive_edges():
    rng = np.random.default_rng(1209)
    pool = list(combinations(range(8), 2))
    for _ in range(100):
        xs = [pool[i] for i in rng.permutation(len(pool))[:10]]
        best = max(n for n in range(5) if any(len(set(sum(s, ()))) == 2 * n
                                              for s in combinations(xs, n)))
        assert maximum(xs) == best
        scores = {frozenset(e): int(rng.integers(2)) for e in xs}
        actual = max((sum(scores[e] for e in t) for t in combinations(scores, 3)
                      if len(set().union(*t)) == 6), default=-1)
        assert reversals(scores) == actual


def test_reversals_must_be_in_the_matching():
    edges = {frozenset(e): 0 for e in [(0, 1), (2, 3), (4, 5)]}
    edges[frozenset((1, 2))] = 1
    assert reversals(edges) == 0
