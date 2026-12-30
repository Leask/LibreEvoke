"""Test local subspace orthogonality and equal-rank controls."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1253_spanprobe import split


def test_exact_span_and_rank():
    x = np.zeros((64, 12))
    x[0, 0], x[1, 0] = 1., -1.
    x[:, 1] = 2. * x[:, 0]
    c = np.stack([x[:, 0], np.roll(x[:, 0], 2)])
    b = c * .25
    fields, energy, rank = split(x, b, c, 1)
    assert rank == 1
    np.testing.assert_allclose(energy[:, 1], [2., 0.], atol=1.e-12)
    for k in (2, 4):
        np.testing.assert_allclose(fields[:, k] + fields[:, k + 1], 2 * b + c, atol=1.e-12)
    old = fields[0].copy()
    c[1] *= 20.
    assert np.array_equal(old, split(x, b, c, 1)[0][0])


def test_zero_and_centering():
    x = np.zeros((64, 12))
    b = np.ones((2, 64))
    fields, energy, rank = split(x, b, b, 2)
    assert rank == 0 and not energy[:, 1:].any()
    assert np.array_equal(fields[:, 2], b)
    with pytest.raises(ValueError):
        split(x + 1., b, b, 2)
