"""Shared-order certificate on test cases with a known global optimum."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1276_jointfloor import WIDTH, optimum, solve
from l1277_rayfloor import certify, ray


def quadratic(center):
    def evaluate(beta):
        d = beta - center
        return .5 * d @ d, d

    return optimum(evaluate)


@pytest.mark.parametrize('angle', [0., .5, 1., 1.9, 2.8, np.pi])
def test_projection_to_bisector(angle):
    e, f = np.eye(WIDTH)[:2]
    a = quadratic(e)
    b = quadratic(3. * (np.cos(angle) * e + np.sin(angle) * f))
    _, info = ray(a, b)
    expected = np.cos(angle / 2.) ** 2
    assert info['certified']
    np.testing.assert_allclose(info['fractions'], expected, atol=1.e-6)
    assert info['upper'] + 1.e-10 >= expected


def test_direction_does_not_require_equal_length():
    e = np.eye(WIDTH)[1]
    a, b = quadratic(e), quadratic(7. * e)
    _, info = ray(a, b)
    assert info['certified'] and info['ratio'] == pytest.approx(7.)
    assert min(info['fractions']) == pytest.approx(1.)
    assert solve(a, b, True)[1]['upper'] < .5


def test_bound_at_nonoptimal_points():
    rng = np.random.default_rng(1277)
    centers = rng.normal(size=(2, 6))
    points = rng.normal(size=(2, 6))
    mu = np.array([.8, 1.2])

    def values(x):
        return 1. - .5 * mu * np.square(x - centers).sum(1)

    top = certify(points, values(points), (centers - points) * mu[:, None], mu)
    for _ in range(128):
        d = rng.normal(size=(1, 6))
        assert top >= min(values(d * rng.random((2, 1))))
