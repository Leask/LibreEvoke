"""Validate identity exclusions and grade capacities."""

from itertools import combinations, combinations_with_replacement
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1244_freshslates import counts, describe, passes, roster


def test_closed_families_and_greedy_whole_lists():
    by = {0: {'x', 'xx'}, 1: {'x'}, 2: set('abcdefghy'), 3: set('jklmnopq'), 4: set('rstuvwzi0'),
          5: set('rstuvwzi')}
    family = {p: p for goods in by.values() for p in goods}
    family.update(y='xx', q='a', z='i')
    graph = {'rows': [[0, 1, ['x']]]}
    prior = dict(family={'xx': 'xx'}, seen=[[0, []]])
    args = family, graph, prior, {q: len(s) for q, s in by.items()}
    result = roster(by, *args)
    assert result == roster(dict(reversed(by.items())), *args)
    assert result['rejected'] == dict(duplicate=1, overlap=1, short=1)
    assert len(result['rows']) == 1
    assert len(result['rows'][0][2]) == 8
    assert not {g for _, g in result['rows'][0][2]}.intersection(result['reserved'])


def test_reject_old_identity_drift():
    with pytest.raises(ValueError, match='Old family'):
        roster({0: {'x'}, 1: set()}, {'x': 1}, {'rows': [[0, 1, []]]},
               dict(family={'x': 2}), {})


def test_label_capacity_by_enumeration():
    def pack(y):
        if len(y) < 2:
            return 0
        return max([pack(y[1:])] + [1 + pack(y[1:i] + y[i + 1:])
                                     for i in range(1, len(y)) if y[0] != y[i]])

    for y in combinations_with_replacement('ESCI', 7):
        assert counts(y) == (sum(a != b for a, b in combinations(y, 2)), pack(y))


def test_identity_preserving_halves_can_lack_information():
    rows = [[1, 8, list(range(8))], [2, 9, list(range(8))]]
    stats = describe(rows, ['EIEIEIEI', 'IIIIEEEE'])
    assert stats['two'] == stats['intact'] == 1
    assert stats['four'] == 2
    assert not passes(stats)
    with pytest.raises(ValueError):
        describe(rows, ['IIIIEEEE', 'EESSSS?I'])
