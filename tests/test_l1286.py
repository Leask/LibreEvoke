"""Check the sign envelope against brute force, clipping and tie guards."""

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

from l1285_localchoice import expected
from l1286_signbound import BOX, coefficients, envelope, inspect, orbit_masks


def test_fractional_edge():
    assert envelope([3, 0, 0, 0], [-2, 0, 0, 0], 1) == (3, Fraction(-3, 2))
    assert envelope([0] * 4, [0] * 4, 1) == (0, None)
    assert envelope([0] * 4, [0] * 4, 0) == (0, 0)


def test_disjoint_classes():
    h, b = np.meshgrid([-1, 0, 1], [-1, 0, 1])
    np.testing.assert_array_equal(sum(orbit_masks(h, b)), (h != 0) | (b != 0))


def test_tie_change():
    x = np.array([[[1, 2], [2, 2]]], dtype=np.int8)
    z = np.ones((1, 2), dtype=np.int8)
    with pytest.raises(Exception, match='Tie changed'):
        coefficients(x, z, z)


@pytest.mark.parametrize('ties', [True, False])
def test_all_corners(ties):
    rng = np.random.default_rng(1286)
    x = rng.integers(0, 2, size=(16, 2, 8), dtype=np.int8) * 2
    if ties:
        x[::2, :, ::3] = 1
    x += 3 * rng.integers(0, 3, size=x.shape, dtype=np.int8)
    signals = rng.integers(-1, 2, size=(16, 8, 2), dtype=np.int8)
    stats, table = inspect(x, signals, x[0, 0])
    h, b = signals.transpose(2, 0, 1)
    canonical = np.where(b == 0, h, b)
    scores = []
    for corner in BOX:
        policy = sum(z * c for z, c in zip(orbit_masks(h, b), corner, strict=True))
        row = expected(x, policy * canonical).sum(0)
        scores.append(row[1])
        for j, name in enumerate(['p', 'v'], 1):
            pred = table['values']['fair'][j] + np.dot(table[name], corner) / table['scale']
            assert pred == row[j]
    assert max(scores) == stats['ceiling']
