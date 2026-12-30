"""Check common refinement including shared and nearly identical roots."""

from fractions import Fraction
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1146_commonpath import beats, join


def path(t):
    return [(Fraction(0), True, 0), (Fraction(0), False, 1),
            (t, True, 2), (t, False, 3)]


def test_shared_events_updated_as_one():
    out = list(join({'a': path(Fraction(1, 3)), 'b': path(Fraction(2, 6))}))
    assert len(out) == 4 and all(x[2] == {'a', 'b'} for x in out)
    assert [x[-1] for x in out] == [{'a': j, 'b': j} for j in range(4)]


def test_equal_rounded_roots_keep_open_interval():
    a = Fraction(1)
    b = a + Fraction(1, 2**80)
    assert float(a) == float(b)
    out = list(join({'a': path(a), 'b': path(b)}))
    assert len(out) == 6
    assert out[3] == (a, False, {'a'}, {'a': 3, 'b': 1})
    assert out[4] == (b, True, {'b'}, {'a': 3, 'b': 2})


def test_strict_at_tie_and_missing_initial():
    assert beats([0, 3], [0, 2], [1])
    assert not beats([0, 3], [0, 2], [0, 1])
    with pytest.raises(ValueError):
        list(join({'a': path(1), 'b': path(2)[1:]}))
