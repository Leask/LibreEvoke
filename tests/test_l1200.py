"""Metadata barriers and deterministic family packing."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1200_locales import eligible, overlap, queries


def test_old_or_test_and_mixed_query_keys_are_blocked():
    rows = [('us', 'train', 1, 'c d', 'z'), ('es', 'train', 2, 'D C', 'x'),
            ('jp', 'test', 3, 'block', 'v'), ('es', 'train', 4, 'other', 'v'),
            ('es', 'train', 4, 'other', 'y'), ('jp', 'train', 5, 'both', 'w'),
            ('es', 'train', 6, 'Both', 's'), ('jp', 'train', 7, 'block', 's')]
    result, banned = queries(rows)
    assert result == {'es': {4: {'y'}}, 'jp': {}}
    assert banned == {'z', 'v'}


def test_joint_closure_blocks_aliases_and_mixed_product_ids():
    rows = [('us', 'a', 'first two three four five six', ''),
            ('es', 'b', 'first two three four five', ''),
            ('jp', 'c', 'two first three four five', ''),
            ('es', 'x', 'one', ''), ('jp', 'x', 'different', ''),
            ('es', 'd', 'two', ''), ('jp', 'e', None, None)]
    fam, info = eligible(rows, set())
    assert list(fam['es']) == ['d']
    assert not fam['jp']
    assert info['mixed_ids'] == 1


def test_two_distinct_families_required_for_pair_and_all_four_cells():
    by = {1: set('abc'), 2: set('abc'), 3: set('ab'), 4: set('cd'), 5: set('dc')}
    fam = dict(a=1, b=1, c=2, d=3)
    stats, data = overlap(by, fam)
    assert (stats['pairs'], stats['rectangles'], stats['packed']) == (2, 3, 1)
    assert data['packing'] == [[1, 2, 'a', 'c']]


def test_accepted_units_are_mutually_disjoint_even_when_query_repeats():
    by = {1: set('abcd'), 2: set('ab'), 3: set('cd'), 4: set('ef'), 5: set('ef')}
    stats, data = overlap(by, {p: k for k, p in enumerate('abcdef')})
    assert stats['packed'] == 2
    assert data['packing'] == [[1, 2, 'a', 'b'], [4, 5, 'e', 'f']]
