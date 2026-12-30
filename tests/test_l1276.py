"""Check the shared objective and the certificate against analytic optima."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1276_jointfloor import WIDTH, ceiling, optimum, orient, paired, solve


def quadratic(center):
    def evaluate(beta):
        d = beta - center
        return .5 * d @ d, d

    return optimum(evaluate)


@pytest.mark.parametrize('direction, expected', [(1, 1.), (0, .5), (-1, 0.)])
def test_equal_orthogonal_opposed(direction, expected):
    e, f = np.eye(WIDTH)[:2]
    h = direction * e if direction else f
    beta, info = solve(quadratic(e), quadratic(h), True)
    assert info['certified']
    np.testing.assert_allclose(beta, .5 * (e + h), atol=1.e-6)
    np.testing.assert_allclose(info['fractions'], expected, atol=1.e-6)
    assert info['upper'] >= expected - 1.e-10


def test_unequal_scales():
    e = np.eye(WIDTH)[0]
    left, right = quadratic(e), quadratic(4. * e)
    beta, info = solve(left, right, True)
    avg, stats = solve(left, right, False)
    assert info['certified'] and stats['certified']
    np.testing.assert_allclose(beta, 1.6 * e, atol=1.e-6)
    np.testing.assert_allclose(avg, 20. / 17. * e, atol=1.e-6)
    assert min(info['fractions']) > min(stats['fractions'])


def test_gap_is_an_upper_bound_off_solution():
    g, h = np.eye(WIDTH)[:2]
    top, mix = ceiling(np.zeros(2), np.stack([g, h]), np.ones(2))
    assert mix == pytest.approx(.5)
    assert top == pytest.approx(.25)


def test_orientation_and_paired_derivative():
    rng = np.random.default_rng(1276)
    m = rng.normal(size=(6, 2))
    x = rng.normal(size=(6, 2, WIDTH))
    y = np.array([-1, -1, 1, 1, 1, -1])
    args = orient(m, x, y)
    other = orient(-m, -x, -y)
    beta = rng.normal(size=WIDTH)
    for a, b in zip(args, other, strict=True):
        np.testing.assert_array_equal(a, b)
    value, grad = paired(beta, *args)
    assert value == pytest.approx(paired(beta, *[z[:, ::-1] for z in args])[0])
    eps = 1.e-5
    dv = [paired(beta + d, *args)[0] - paired(beta - d, *args)[0] for d in eps * np.eye(WIDTH)]
    np.testing.assert_allclose(grad, np.array(dv) / (2 * eps), atol=1.e-9)
