"""Check slot moment equations and constrained query-only inference."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1289_slotmoment import (
    RIDGE, design, fit, grid, learn, normalize, orient, policy, project, validate_teacher,
)


def test_masked_kronecker_matches_explicit_regression():
    rng = np.random.default_rng(51)
    x = rng.normal(size=(6, 5, 3))
    y = rng.normal(size=(6, 2, 5))
    ok = rng.random((6, 2)) > .3
    y[~ok] = 1.e9
    b, a, spectrum = fit(x, y, ok)
    xx = np.repeat(x[:, None], 2, axis=1)[ok]
    yy = y[ok]

    def solve(features, labels):
        lhs = features.T @ features + len(labels) * RIDGE * np.eye(features.shape[1])
        return np.linalg.solve(lhs, features.T @ labels)

    np.testing.assert_allclose(b, solve(xx.reshape(-1, 3), yy.ravel()))
    pairs = np.stack([np.kron(z, z) for z in xx]).reshape(-1, 9)
    targets = (yy[:, :, None] * yy[:, None, :]).ravel()
    vals, vec = np.linalg.eigh(solve(pairs, targets).reshape(3, 3))
    np.testing.assert_allclose(spectrum, vals, atol=1.e-12)
    np.testing.assert_allclose(a, (vec * vals.clip(min=0.)) @ vec.T, atol=1.e-12)


def test_invariance_and_mask():
    rng = np.random.default_rng(7)
    axes = rng.normal(size=(8, 2, 2, 64))
    axes[2, 1] = 2.
    x = rng.normal(size=(8, 64, 7))
    _, ok = normalize(axes, -1)
    assert ok.sum() == 30
    left, right = learn(x, axes, 0), learn(x, -axes, 0)
    np.testing.assert_allclose(left['signed'], -right['signed'])
    np.testing.assert_allclose(left['power'], right['power'])
    np.testing.assert_array_equal(left['perm'], right['perm'])
    with pytest.raises(Exception, match='Missing votes'):
        learn(x, axes * 0., 0)


def test_ties_and_negative_alignment():
    step = np.array([[1., -1.], [1., -1.]])
    obs = orient(step, np.array([[0., 0.], [0., 1.]]))
    np.testing.assert_array_equal(obs, [step[0], -step[1]])


def test_singleton_cost_and_quadratic():
    rng = np.random.default_rng(50)
    bank = rng.normal(size=(1024, 20))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    ids = np.stack([rng.choice(1024, 64, replace=False) for _ in range(8)])
    rows = dict(qi=ids, qw=rng.uniform(.01, .85, size=ids.shape).astype('e'))
    x = design(rows, bank)
    params = learn(x, rng.normal(size=(8, 2, 2, 64)), 1)
    moves, trace = policy(rows, x, params)
    assert not trace[:, 1].any()
    one = {k: v[3:4] for k, v in rows.items()}
    solo = policy(one, design(one, bank), params)[0]
    for k, delta in moves.items():
        np.testing.assert_array_equal(delta[3:4], solo[k])
        if k != 'base':
            np.testing.assert_equal(abs(delta).sum(1), abs(moves['raw']).sum(1))
    a = params['power'][0]
    start, end = moves['signed'], moves['power']
    literal = x @ a @ x.transpose(0, 2, 1)
    np.testing.assert_allclose(project(x, a, end), (literal @ end[:, :, None])[:, :, 0])
    assert ((project(x, a, end) * end).sum(1) + 1.e-10 >= (project(x, a, start) * start).sum(1)).all()


def test_teacher_rejects_cost_mismatch():
    ids = np.arange(64)[None]
    w = np.full_like(ids, .125, dtype=float)
    raw = grid(ids, w, w[:, :, None])(np.ones(1))
    rows = dict(qi=ids, qw=w, length=[4], grade=np.array([0, 0, 1, 1]),
                di=np.zeros((4, 1), dtype=int), dw=np.ones((4, 1)), step=raw)
    moves = np.tile(raw[:, None, None], (1, 2, 2, 1))
    axes = np.zeros_like(moves)
    old = np.zeros((1, 2, 12, 4))
    old[:, :, :, 1::2] = 1. / np.log2(3.)
    _, values = validate_teacher(rows, axes, moves, old)
    assert values.shape == (1, 2, 10, 4)
    moves[0, 1, 1] = 0.
    with pytest.raises(Exception, match='Equal cost'):
        validate_teacher(rows, axes, moves, old)
