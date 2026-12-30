"""Matching under family and exposure exclusions."""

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

from l1208_triples import inventory, pack, triple


def test_skip_dead_end_and_collapse_alias():
    family = {i: i for i in range(6)}
    family[6] = 4
    edges = [(0, 1), (2, 0), (1, 3), (6, 5), (5, 4)]
    assert triple(edges, family, set()) == (2, 0, 1, 3, 6, 5)
    assert triple(edges, family, {4}) is None


def test_match_against_exhaustive_enumeration():
    rng = np.random.default_rng(12)
    family = {i: i % 8 for i in range(11)}
    pool = list(combinations(family, 2))
    for _ in range(96):
        edges = [pool[i] for i in rng.permutation(len(pool))[:12]]
        banned = {int(rng.integers(8))}
        found = triple(edges, family, banned)
        brute = next((sum(t, ()) for t in combinations(edges, 3)
                      if len({family[d] for e in t for d in e} - banned) == 6), None)
        assert found == brute


def test_separate_packs_and_prior_overlap():
    catalog = dict(family={i: i for i in range(6)}, rows=[[1, 2, list(range(6))]])
    grades = {(q, d): 'E' if (q + d) % 2 else 'I' for q in (1, 2) for d in range(6)}
    info, rows = inventory(catalog, grades, [[3, 4, 0, 4]], [[1, 5, 0, 2, 3, 5]])
    assert info['triple'] == info['double'] == info['n'] == 1
    assert info['prefix']['query'] == 0 and info['union']['query'] == 1
    assert info['union']['neither'] == 0 and not rows['excluded']
    edges = [(0, 1), (2, 3), (4, 5)]
    assert len(pack({(1, 2): edges, (4, 5): edges}, catalog['family'])) == 1
