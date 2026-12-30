"""Two-sided grade support and disjoint witness tests."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from itertools import combinations, product
from l1201_supply import contrasts, double_witness, keys, statistics, unique_cases


def test_four_strict_grades_are_required():
    r = (1, 2, 'a', 'b')
    for values in product('ESCI', repeat=4):
        labels = dict(zip(sorted(keys([r])), values, strict=True))
        order = ['ESCI'.index(y) for y in values]
        x = order[0] - order[1]
        y = order[2] - order[3]
        k, exact, extreme = contrasts(labels, r)
        assert (k == 'reverse') == (x * y < 0)
        assert exact == (x * y < 0 and order.count(0) == 2)
        assert extreme == (exact and order.count(3) == 2)
    with pytest.raises(KeyError):
        contrasts({(1, 'a'): 'E'}, r)


def test_four_family_matching_agrees_with_brute_force():
    edges = list(combinations(range(5), 2))
    for mask in product((False, True), repeat=len(edges)):
        graph = [e for e, keep in zip(edges, mask, strict=True) if keep]
        want = any(set(a).isdisjoint(b) for a, b in combinations(graph, 2))
        assert double_witness(graph + graph) == want


def test_multiple_reversals_do_not_inflate_disjoint_units():
    data = dict(rows=[[1, 2, list('abcde')]], family=dict(a=0, b=1, c=2, d=3, e=0))
    grades = {(q, k): v for q, s in enumerate(['ESES' + 'E', 'SESE' + 'S'], 1)
              for k, v in zip('abcde', s, strict=True)}
    rows = list(unique_cases(data))
    assert len(rows) == 9
    info, result = statistics(rows, grades, data['family'])
    assert info['reverse'] == 6
    assert info['packed'] == info['repeated'] == info['pairs'] == 1
    assert info['exact'] == 6 and info['extreme'] == 0
    assert statistics(reversed(rows), grades, data['family'])[1] == result
