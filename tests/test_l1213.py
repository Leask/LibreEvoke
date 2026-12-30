"""Order cells and endpoint behavior at exact fixed movement."""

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

from l1207_pairedstep import transport
from l1211_separate import trim
from l1213_rayfan import changes, priorities, slopes


def test_all_orders_including_ties():
    a = np.array([3, 2, 2, 1, 1], dtype=int)
    b = np.array([2, 0, 0, 1, -2], dtype=int)
    coef = np.array(list(slopes(a, b)))
    p = priorities(a, b, coef)
    observed = {tuple(np.sign(np.subtract.outer(v, v)).ravel()) for v in p}
    for den in range(1, 17):
        for num in range(-25, 26):
            r = a * den + b * num
            assert tuple(np.sign(np.subtract.outer(r, r)).ravel()) in observed
    events = {Fraction(int(y), int(x)) for x, y, regular in coef if not regular}
    assert Fraction(-1, 2) in events
    assert Fraction(1, 1) in events


def test_no_priority_overflow():
    big = 2 ** 35
    c = np.array([[big, -big, 1]], dtype=np.int64)
    out = priorities(np.array([big]), np.array([-big]), c)
    assert out[0, 0] == 2 * big * big


def test_vectorized_fan_matches_original_moves():
    rng = np.random.default_rng(3)
    for _ in range(20):
        ids = rng.permutation(8)
        w = rng.uniform(.25, 3., 8).astype('e').astype(float)
        h = rng.integers(-3, 4, (30, 8))
        target = rng.integers(-10, 11, 8)
        unit = 2. ** (int(np.frexp(w.max())[1]) - 11)
        cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / unit).astype(int)
        size = int(cap.sum() // 3)
        change, valid = changes(h, cap, size, ids, target * unit)
        for i, ray in enumerate(h):
            step = transport(w, ray, ids)
            assert valid[i] == (abs(step).sum() >= 2 * size * unit)
            if valid[i]:
                assert trim(step, ray, ids, size * unit) @ target == change[i]
            else:
                assert change[i] == 0.


def test_ties_cannot_fund_motion():
    h = np.array([[0, 0, 0, 0], [0, 1, 1, 2]])
    delta, valid = changes(h, np.ones(4, int), 2, np.arange(4), np.arange(4))
    assert not valid.any()
    assert not delta.any()
