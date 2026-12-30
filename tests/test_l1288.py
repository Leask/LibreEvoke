"""Verify query-only actions, power regression and masked response targets."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1288_motionpower import RIDGE, design, learn, lift, menu, responses, select, solve, validate_teacher


def test_slot_permutation_and_replay():
    rng = np.random.default_rng(41)
    ids = rng.choice(512, 64, replace=False)
    w = rng.uniform(.1, .9, size=64).astype('e').astype(float)
    p = rng.permutation(64)
    d = menu(ids, w)
    np.testing.assert_array_equal(d, menu(ids, w))
    np.testing.assert_array_equal(menu(ids[p], w[p]), d[:, p])
    assert d.shape == (63, 64)
    assert not d.sum(1).any()
    assert np.ptp(abs(d).sum(1)) == 0


def test_independent():
    rng = np.random.default_rng(22)
    bank = rng.normal(size=(1024, 20))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    ids = np.stack([rng.choice(1024, 64, replace=False) for _ in range(4)])
    w = rng.uniform(.01, .8, size=ids.shape).astype('e').astype(float)
    moves = np.stack([menu(i, v) for i, v in zip(ids, w, strict=True)])
    z = design(ids, w, bank, moves)
    y, active = responses(moves, rng.normal(size=(4, 2, 2, 64)))
    params = learn(z, y, active, 0)
    solo = design(ids[2:3], w[2:3], bank, moves[2:3])
    np.testing.assert_array_equal(select(z, params)[2:3], select(solo, params))
    np.testing.assert_array_equal(lift(z), lift(-z))
    np.testing.assert_array_equal(select(z, params), -select(-z, params))


def test_zero_halves():
    delta = np.array([[[1., -1.], [.5, -.5]]])
    votes = np.zeros((1, 2, 2, 2))
    votes[0, 0, 0, 0] = 1.
    y, ok = responses(delta, votes)
    assert ok.sum() == 1
    np.testing.assert_allclose(np.square(y[ok]).mean(), 1.)
    assert not y[~ok].any()


def test_masked_ridge_is_stacked_fit():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(6, 9, 4))
    y = rng.normal(size=(6, 2, 9))
    ok = rng.random((6, 2)) > .4
    xx = np.repeat(x[:, None], 2, axis=1)[ok].reshape(-1, 4)
    yy = y[ok].reshape(-1)
    answer = np.linalg.solve(xx.T @ xx + RIDGE * len(yy) * np.eye(4), xx.T @ yy)
    np.testing.assert_allclose(solve(x, y, ok), answer)
    y[~ok] = 1.e8
    np.testing.assert_allclose(solve(x, y, ok), answer)


def test_orientation_cannot_change_power():
    rng = np.random.default_rng(49)
    y = rng.normal(size=(6, 2, 2, 10))
    x = rng.normal(size=(6, 10, 7))
    ok = np.ones(y.shape[:3], bool)
    a, b = learn(x, y, ok, 1), learn(x, -y, ok, 1)
    np.testing.assert_allclose(a['power'], b['power'])
    np.testing.assert_allclose(a['signed'], -b['signed'])
    np.testing.assert_array_equal(a['perm'], b['perm'])


def test_all_motion_costs():
    ids = np.arange(64)
    w = np.full(64, .125)
    moves = menu(ids, w)[None]
    rows = dict(qi=ids[None], qw=w[None], length=[4], grade=np.array([0, 0, 1, 1]),
                di=np.arange(4)[:, None], dw=np.ones((4, 1)), step=moves[:, 0].copy())
    axes = np.zeros((1, 2, 2, 64))
    old = np.zeros((1, 2, 12, 4))
    _, values = validate_teacher(rows, moves, axes, old)
    assert values.shape == (1, 2, 13, 4)
    moves[0, -1] = 0.
    with pytest.raises(Exception, match='Equal budget'):
        validate_teacher(rows, moves, axes, old)
