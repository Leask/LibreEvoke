"""Compare batched finite influence with direct full recomputation."""

from itertools import combinations
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1284_caseimpact import measure, radius


@pytest.mark.parametrize('inactive', [0, 1, 3, 6])
def test_exhaustive(inactive):
    rng = np.random.default_rng(1284)
    a = rng.integers(-1, 2, size=(7, 2, 6, 2))
    b = rng.integers(-1, 2, size=(7, 2, 8, 2))
    base = rng.integers(-1, 2, size=(6, 2))
    a[:, :, :inactive] = base[:inactive]
    _, result = measure(a, b, base)
    for name, i, j in [('origin', 1, 0), ('dest', 0, 1), ('two_origin', 2, 0),
                       ('two_dest', 0, 2), ('mixed', 1, 1)]:
        rows, empty = [], 0
        for ix in combinations(range(6), 6 - i):
            x = a[:, :, ix, :].sum(2)
            strong = (x > base[list(ix)].sum(0)).all(-1)
            active = strong & (x > x[:, ::-1]).all(-1)
            for iy in combinations(range(8), 8 - j):
                y = b[:, :, iy, :].sum(2)
                if active.any():
                    rows.append((y[active] - y[:, ::-1][active]).mean(0))
                else:
                    empty += 1
        ref = result['strata'][name]
        assert ref['empty'] == empty and ref['count'] == len(rows) + empty
        if rows:
            np.testing.assert_allclose(ref['low'], np.min(rows, 0))
            np.testing.assert_allclose(ref['high'], np.max(rows, 0))
            np.testing.assert_array_equal(ref['nonnegative'], (np.array(rows) >= 0).sum(0))
        else:
            assert ref['low'] is None and ref['high'] is None


def test_radius():
    values = np.array([[-2, -4], [-2, 1], [-2, -1], [1, 1]])
    np.testing.assert_array_equal(radius(values), [3, 1])
    np.testing.assert_array_equal(radius(-values), [0, 0])
