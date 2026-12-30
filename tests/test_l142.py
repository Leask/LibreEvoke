"""Exposure masking checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l141_mining import mine
from l142_run import matched, restricted


def test_matches_independent_masked_mining():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(8, 15))
    p = np.roll(np.arange(15), 1)
    mask = rng.random((15, 8)) < .25
    y = restricted(x, p, mask)
    for i, m in enumerate(mask):
        assert np.array_equal(y[i], mine(x, np.flatnonzero(~m), p)[i])


def test_same_number_removed_per_item():
    m = np.eye(10, dtype=bool)
    y = matched(m, [1, 3], 19)
    assert y[:, [1, 3]].sum() == 10
    assert (y.sum(1) == 1).all()
