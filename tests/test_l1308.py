"""Check signed agreement and projected direction contrasts."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1308_repeatspace import contrasts, projections


def example():
    rng = np.random.default_rng(456)
    z = rng.normal(size=(3, 64, 21))
    u, _ = np.linalg.qr(z - z.mean(1, keepdims=True))
    return np.split(u, 3, axis=2)


def test_sign_and_scale():
    x, t, f = example()
    y = np.stack([2. * t[..., 0], -t[..., 0]], axis=1)
    active, product, rays = projections((x, t, f), y)
    assert active.all()
    np.testing.assert_allclose(product, np.tile([0., -1., 0., -1., 0.], (3, 1)), atol=1.e-12)
    np.testing.assert_allclose(rays[:, :, 0], y, atol=1.e-12)
    np.testing.assert_allclose(rays[:, :, 3], -y, atol=1.e-12)


def test_missing_half():
    x, t, f = example()
    y = np.stack([x[..., 1], f[..., 2]], axis=1)
    y[1, 0] = 0.
    ok, p, _ = projections((x, t, f), y)
    np.testing.assert_equal(ok, [True, False, True])
    np.testing.assert_equal(p[1], 0.)


def test_reference_and_cell_order():
    s = np.array([[.1, .03, .02, .34, .21]])
    v = np.arange(12).reshape(1, 6, 2)
    np.testing.assert_allclose(contrasts(s, v), [[.03, .01, 0., -2., -2., -4., -4.]], atol=1.e-12)


def test_half_labels_are_isolated():
    f = example()
    y = np.random.default_rng(123).normal(size=(3, 2, 64))
    before = projections(f, y)[2]
    y[:, 1] *= -10.
    after = projections(f, y)[2]
    np.testing.assert_equal(before[:, 0], after[:, 0])
