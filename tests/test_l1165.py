"""Tests for reference masses and simultaneous component effects."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1165_meanoffset import decompose, expected, fp16, mass, screen


def test_background_matches_explicit_and_ignores_held():
    q = csr_matrix([[1., 2.], [0., 1.], [3., 1.], [50., 90.]])
    d = csr_matrix([[1., 1.], [0., 2.]])
    fp16(q)
    w = mass(np.array([0, 0, 1, 2]), np.array([1, 1, 2, 9]))
    np.testing.assert_allclose(w[:, 1], [.25, .25, .5, 0.])
    y = expected(q, d, w, np.arange(2))
    q.data[-1] *= 100.
    np.testing.assert_allclose(y, expected(q, d, w, np.arange(2)))


def test_share_split_and_quantization_guard():
    table = {}
    for name, sign in [('dual', -1), ('ordinary', 1), ('agree', 1)]:
        values = dict(live=0, radial=20, continuous=20, common=16, rest=4, balanced=18, other=2)
        table[name] = {'arms': {k: [[sign * v] * 3] * 2 for k, v in values.items()}}
    parts = decompose(table)
    assert parts['W']['common'][0] == -16.
    assert screen(parts) == dict(shared=True, residual=False, rounding_small=True)
    parts['W']['rounding'][0] = 2.
    assert not screen(parts)['rounding_small']
