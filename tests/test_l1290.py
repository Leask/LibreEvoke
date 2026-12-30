"""Check cross-panel supervision and equal-resource comparisons."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1290_pairmoment import RIDGE, account, cross, decompose, design, learn, policy


def test_exact_pair_identity_and_partial_panels():
    step = np.tile([1., -1.], (3, 2, 1))
    votes = np.tile([1., -1.], (3, 2, 2, 1))
    votes[1, 1] *= -1.
    votes[2, 0] = 0.
    matched, single = decompose(step, votes)
    np.testing.assert_array_equal(matched[:, 0], [[1., 1., 0.], [1., -1., 2.]])
    assert len(single) == 5
    info = account(step, votes, 0, [1])
    assert info['n'] == 2
    np.testing.assert_equal(info['interval'], np.zeros((2, 1, 3)))
    with pytest.raises(ValueError, match='Missing paired'):
        decompose(step, votes * 0.)


def test_explicit_outer():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(15, 5, 3))
    y = rng.normal(size=(15, 2, 5))
    signs = rng.choice([-1., 1.], len(y))
    z = np.stack([np.kron(v, v) for v in x]).reshape(-1, 9)
    rhs = signs[:, None, None] * y[:, 0, :, None] * y[:, 1, None, :]
    target = .5 * (rhs + rhs.transpose(0, 2, 1))
    raw = np.linalg.solve(z.T @ z + len(z) * RIDGE * np.eye(9), z.T @ target.ravel())
    eig, vec = np.linalg.eigh(raw.reshape(3, 3))
    a, spectrum = cross(x, y, signs)
    np.testing.assert_allclose(spectrum, eig, atol=1.e-12)
    np.testing.assert_allclose(a, (vec * eig.clip(min=0.)) @ vec.T, atol=1.e-12)
    np.testing.assert_allclose(a, cross(x, y[:, ::-1], signs)[0], atol=1.e-12)


def test_identical_halves_and_joint_mask():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(12, 64, 7))
    y = np.repeat(rng.normal(size=(12, 1, 2, 64)), 2, axis=1)
    y[1, 0, 1] = 0.
    y[3, 1, 0] = 0.
    a = learn(x, y, 1)
    y[1, 1] += rng.normal(size=(2, 64))
    y[3, 0] *= -1.
    b = learn(x, y, 1)
    assert a['keep'].sum() == 10
    np.testing.assert_allclose(a['power'][0], a['power'][-1], atol=1.e-12)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_singleton_cost():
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
