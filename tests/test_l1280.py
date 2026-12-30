"""Exhaustive interval and tie checks on a tiny artificial line family."""

from fractions import Fraction
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1216_companions import transfer
from l1280_orderpath import END, START, combine, crossings, episode, path, screen


@pytest.mark.parametrize('kind', ['integer', 'coincident', 'constant', 'endpoint'])
def test_against_direct_all_intervals(kind):
    rng = np.random.default_rng(1280)
    ids = rng.permutation(64)
    w = rng.uniform(.01, .4, 64).astype('e').astype(float)
    a, b = rng.integers(-6, 7, size=(2, 64))
    if kind == 'coincident':
        b = -a
    elif kind == 'constant':
        a, b = 0 * a, 0 * b
    elif kind == 'endpoint':
        a *= 0
    keys, moves, _ = path(ids, w, a, b)
    times = {Fraction(0), Fraction(1)}
    for i in range(64):
        for j in range(i):
            u, v = int(a[i] - a[j]), int(b[i] - b[j])
            if u != v and 0 < Fraction(u, u - v) < 1:
                times.add(Fraction(u, u - v))
    times = sorted(times)
    assert times == crossings(a, b)
    for i, t in enumerate(times):
        direct = [t] if t == 1 else [t, (t + times[i + 1]) / 2]
        for right, k in enumerate(direct):
            priority = (k.denominator - k.numerator) * a + k.numerator * b
            if not np.ptp(priority):
                priority = w
            expected = transfer(ids, w, priority)[0]
            at = max(j for j, key in enumerate(keys) if key <= (t, right))
            np.testing.assert_array_equal(expected, moves[at])


def test_simultaneous_changes_do_not_give_a_fictitious_win():
    point = Fraction(1, 3), 0
    good, bad = np.array([1., 0., 0.]), np.array([-1., 0., 0.])
    times = episode([{START: bad, point: good}, {START: good, point: bad}])
    assert list(times) == [START]
    assert not times[START].any()


def test_isolated_tie_and_oracle():
    point, span = (Fraction(1, 2), 0), (Fraction(1, 2), 1)
    low, high = np.array([0, 0, 1]), np.array([1, 1, 2])
    front = combine([{START: low, point: high, span: low}, {START: low, END: high}])
    assert screen(front, [1, 1, 3]) == dict(any=True, stable=False, length=0.)
    assert not screen(front, [2, 2, 4])['any']
    assert screen(front, [0, 0, 2])['length'] == 1.


def test_guard_extreme_integers():
    with pytest.raises(Exception, match='Integer range'):
        crossings(np.array([2 ** 46, 0]), np.array([0, 1]))
