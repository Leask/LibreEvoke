"""Gradient and isolation checks for the two-factor intervention."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1276_jointfloor import WIDTH, orient, paired
from l1279_oddmask import centered, fit_reversal


def sample():
    rng = np.random.default_rng(1279)
    return rng.normal(size=(24, 2)), rng.normal(size=(24, 2, WIDTH)), np.tile([-1, 1], 12)


def test_zero_gradient_reverses_exactly():
    m, x, y = sample()
    zero = np.zeros(WIDTH)
    g = centered(m, x, y, True)(zero)[1]
    f = centered(m, x, -y, True)(zero)[1]
    np.testing.assert_allclose(g, -f, atol=1.e-13)
    assert np.linalg.norm(g) > 0.


def test_equal_curvature_and_first_derivative():
    m, x, y = sample()
    raw, odd = (centered(m, x, y, t) for t in (False, True))
    b = np.arange(WIDTH) / WIDTH
    zero = np.zeros(WIDTH)
    np.testing.assert_allclose(raw(b)[1] - odd(b)[1], raw(zero)[1] - odd(zero)[1], atol=1.e-13)
    assert raw(zero)[0] == odd(zero)[0]
    eps = 1.e-5
    delta = [odd(b + d)[0] - odd(b - d)[0] for d in np.eye(WIDTH) * eps]
    np.testing.assert_allclose(np.array(delta) / (2 * eps), odd(b)[1], atol=1.e-9)


def test_original_loss():
    m, x, y = sample()
    b = np.arange(WIDTH)
    value, g = centered(m, x, y, False)(b)
    old, grad = paired(b, *orient(m, x, y))
    assert old == value
    np.testing.assert_array_equal(grad, g)


@pytest.mark.parametrize('shuffle', [False, True])
def test_excluded_rows_cannot_change_the_fit_at_fixed_scale(shuffle):
    m, x, y = sample()
    keep = np.arange(len(y)) % 3 != 1
    beta = fit_reversal(m, x, y, keep, True, shuffle)[0]
    m[~keep] = -1.e3
    x[~keep] = 1.e5
    y[~keep] *= -1
    changed = fit_reversal(m, x, y, keep, True, shuffle)[0]
    np.testing.assert_array_equal(beta, changed)
