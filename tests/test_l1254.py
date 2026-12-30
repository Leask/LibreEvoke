"""Test joint exclusions and symmetric matching."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1254_bankclosure import closure, quarantine, summary


def test_ambiguous_entries_all_removed():
    z = quarantine(['abcd', 'efgh'], dict(zip('abcdefgh', [1, 2, 3, 4, 1, 6, 7, 8])), {2: 5})
    assert z['keep'].tolist() == [[2, 3], [1, 2]]
    assert z['flags'].tolist() == [[32, 5, 0, 0], [32, 0, 0, 0]]
    assert summary(z)['reasons']['other_locale'] == [1, 0]
    assert not summary(z)['passed']


def test_cross_market_bridge_and_mixed_id():
    rows = [('us', 'a', 'alpha', ''), ('us', 'b', 'beta', ''),
            ('es', 'c', 'alpha', ''), ('jp', 'b', 'delta', '')]
    inv = dict(records=4, components=3)
    z = closure(rows, [['a'], ['b']], {}, {('jp', 'b'): 3}, inv)
    assert z['flags'].tolist() == [[1], [16]]
    with pytest.raises(ValueError):
        closure(rows, [['a'], ['b']], {}, {('es', 'c'): 0}, inv)
