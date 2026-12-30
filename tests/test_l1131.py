"""Check reserved aliases and disjoint cohorts."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l13_data import group
from l1131_banks import allocate, audit, shortlist


def test_exclusions_apply_before_greedy():
    rows = [(i, text, p, False, 'train') for i, text in enumerate(
        ['Apple new', 'new Apple', 'seen', 'blue', 'ok', 'visible'])
            for p in range(i * 10, i * 10 + 9)]
    rows += [(10, 'SEEN', 41, False, 'test'), (11, 'Blue!', 40, True, 'train')]
    chosen, blocked, names, forbidden = shortlist(rows, {0}, set())
    assert [q for q, _ in chosen] == [5]
    assert names[1] in forbidden and {0, 40, 41} <= blocked
    assert shortlist(reversed(rows), {0}, set())[0] == chosen


def test_family_rejection_does_not_consume():
    rows = [[0, list(range(8))], [1, list(range(1, 9))], [2, list(range(8, 17))]]
    fam = {i: i for i in range(18)}
    fam[0] = fam[17]
    banks, skipped = allocate(rows, fam, {17}, 1)
    assert skipped == 1 and banks[0][0][0] == 1
    assert banks[1][0][1] == list(range(9, 17))
    names = {q: group(str(q)) for q, _ in rows}
    assert audit(rows, banks, names, set(), set(), fam, {17})['products'] == 16
    with pytest.raises(ValueError):
        audit(rows, banks, names, set(), {names[1]}, fam, {17})


def test_cannot_pad_by_duplicates():
    rows = [[0, list(range(16))]]
    banks, skipped = allocate(rows, {i: i % 6 for i in range(16)}, set())
    assert banks == [[], []] and skipped == 1
