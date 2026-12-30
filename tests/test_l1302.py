"""Test duplicate exclusion and replay against explicit copies."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1302_sourceboot import RIDGE, draw, outside, refit, sense, summary, totals


def test_cluster_exclusion():
    q = np.array([0, 0, 1, 2])
    key = np.array([1, 2, 1, 1])
    c, y = np.array([2, 1, 2, 1]), np.array([-2, 1, 2, -1])
    w = np.array([5, 2, 0])
    m = outside(q, key, c, y, w)
    np.testing.assert_allclose(m, [4 / 6, 0., -10 / 12, -6 / 16])
    w[0] += 10
    np.testing.assert_equal(outside(q, key, c, y, w)[:2], m[:2])


def test_refit_copies():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(4, 64, 3))
    z = rng.normal(size=(4, 3))
    y = np.array([1., 1., -1., -1.])
    moments = np.arange(4), np.zeros(4, int), np.ones(4), y, z, y[:, None] * z
    w = draw(4, 4, 0)
    fit = refit(x, np.ones(4), moments, w)
    np.testing.assert_allclose(sense(x, fit)[1][0], np.ones(3))
    for b, row in enumerate(w):
        ids = np.repeat(np.arange(4), row)
        gram = sum(x[i].T @ x[i] / 64 for i in ids) + RIDGE * 4 * np.eye(3)
        rhs = np.zeros((3, 3))
        for q in ids:
            others = y[ids[ids != q]]
            m = others.sum() / (len(others) + 2)
            rhs += np.outer(z[q], [y[q] - m, y[q], m])
        np.testing.assert_allclose(gram @ fit[b].T, rhs, atol=1.e-12)


def test_episodes():
    m = np.ones((2, 4, 2, 3, 1, 1))
    m[1, :, :, 0] = -1
    m[0, 0, 1, 0] = 0
    out = totals(m)
    np.testing.assert_equal(out[:, 0, 0], [[.75, .75, 4.], [0., -1., 4.]])


def test_gate_checks_joint_draws():
    ordinary = np.zeros((1, 11, 3, 2))
    ordinary[:, :, 0] = 1.
    dual = np.ones((1, 11, 3, 3))
    saved = dict(ordinary=ordinary, dual=dual, scale=np.ones((11, 3)), cosine=np.ones((11, 3)))
    assert summary(saved)['passed']
    dual[:, 1:4, 0, 2] = -1.
    assert summary(saved)['info'] == [10, 7, 7]
    assert not summary(saved)['passed']
