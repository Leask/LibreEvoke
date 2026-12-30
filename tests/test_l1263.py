"""Check marginal invariance and independent vote transfer."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1263_tokenfield import field, responses


def test_independent_shift_changes_only_coordination():
    value = np.ones((2, 64))
    value[0, :2] = 0.
    shift = np.zeros(64, dtype=int)
    shift[1] = 1
    h = np.zeros((2, 64))
    h[0, 0] = 1.
    kernel = responses(np.ones(64), value, shift)
    np.testing.assert_array_equal(kernel[0].diagonal(), kernel[1].diagonal())
    first, second = field(kernel, h, -h)
    assert not second.any()
    np.testing.assert_array_equal(first[:, :2],
                                  [[.25, .25], [.25, -.25], [.25, 0.], [0., .25],
                                   [0., -.25], [-.25, -.25], [1., 0.]])
    assert not first[:, 2:].any()


def test_common_shift_and_empty_matrix():
    rng = np.random.default_rng(1263)
    positive = rng.uniform(.1, 1., 64)
    v = rng.uniform(0., 1., (9, 64))
    k = responses(positive, v, np.full(64, 5))
    np.testing.assert_allclose(k[0], k[1], atol=1.e-14)
    assert not responses(positive, v[:0], np.zeros(64, dtype=int)).any()
    assert not responses(positive, np.tile(v[0], (17, 1)), np.full(64, 6)).any()
    h = rng.normal(size=(2, 64))
    a = (positive - v) / np.maximum(positive, v)
    a -= a.mean(0)
    np.testing.assert_allclose(field(k, h, h)[:, 0], ((h @ a.T) @ a) / len(v), atol=1.e-13)
