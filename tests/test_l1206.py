"""Do not count shared questions or product aliases twice."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1206_witnesspack import inventory, pack, pick


def test_first_edge_may_block_a_feasible_pair():
    family = dict(a=1, b=2, c=3, d=4, e=4)
    edges = [('a', 'b'), ('a', 'c'), ('b', 'd')]
    assert pick(edges, family, set()) == ('a', 'c', 'b', 'd')
    assert pick(edges, family, {2}) is None
    assert pick([('a', 'e'), ('b', 'd')], family, set()) is None


def test_global_exclusions_and_overlap():
    family = {i: i for i in range(12)}
    groups = {(0, 1): [(0, 1), (2, 3)], (2, 3): [(4, 5), (6, 7)],
              (2, 4): [(8, 9), (10, 11)]}
    assert len(pack(groups, family)) == 2
    assert not pack(groups, family, [[1, 2, 0, 5]])
    assert len(pack(groups, family, [[8, 9, 1, 11]])) == 1


def test_only_strict_reversals_and_count_prior():
    catalog = dict(family={i: i for i in range(5)}, rows=[[1, 2, [0, 1, 2, 3]]])
    grades = {(q, d): 'E' if (q + d) % 2 else 'I' for q in (1, 2) for d in range(4)}
    info, rows = inventory(catalog, grades, [[3, 4, 0, 4]])
    assert info['repeated'] == info['family'] == info['n'] == 1
    assert not rows['excluded'] and not info['neither']
    grades[1, 0] = 'I'
    assert inventory(catalog, grades, [])[0]['repeated'] == 0
