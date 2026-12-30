"""Check legal support, regret and the optimization certificate."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1268_coordfit import blocks, design
from l1216_companions import transfer
from l1270_movespo import encode, learn, optimize, policy


def fixture():
    rng = np.random.default_rng(1270)
    bank = rng.normal(size=(91, 16))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    ids = np.stack([rng.permutation(91)[:64] for _ in range(70)])
    w = rng.uniform(.05, .5, ids.shape).astype('e')
    y = rng.normal(size=(70, 64, 2))
    return ids, w, bank, y


def test_oracle_and_upper_bound():
    ids, w, _, y = fixture()
    decide = policy(ids, w)
    h = y[:, :, [0, 1, 0]]
    h[5] = 0.
    s = np.roll(h, 7, axis=1)
    base = decide(h)
    base[5] = 0.
    move = decide(s)
    for i in range(len(ids)):
        oracle = transfer(ids[i], w[i].astype(float), s[i, :, 0])[0]
        np.testing.assert_allclose(oracle / abs(oracle).sum(), move[i, :, 0])
    upper = ((2 * s - h) * (decide(2 * s - h) - base)).sum(1)
    regret = (h * (base - move)).sum(1)
    assert np.all(upper >= regret - 1.e-12)
    assert np.all(regret >= -1.e-12)


def test_bounds_and_primal():
    ids, w, bank, y = fixture()
    x = np.concatenate([design(v, u, 'coord') for _, v, u in blocks(ids, w, bank)])
    h = y[:, :, [0, 1, 0]]
    decide = policy(ids, w)
    beta, cert = optimize(x, h, decide, limit=12)
    dual, upper = cert['trace'][-1]
    s = x @ beta
    primal = ((2 * s - h) * (decide(2 * s - h) - decide(h))).sum(1).mean(0)
    primal += .5 * np.square(beta).sum(0) / len(beta)
    np.testing.assert_allclose(primal, upper)
    assert (np.diff(cert['trace'][:, 0], axis=0) >= -1.e-10).all()
    assert (dual <= primal + 1.e-10).all()


def test_ridge_and_grid():
    ids, w, bank, y = fixture()
    params, gap, cert = learn(ids, w, bank, y)
    assert (gap >= -1.e-10).all()
    assert (cert['weight'] >= 0.).all()
    x = np.concatenate([design(v, u, 'coord') for _, v, u in blocks(ids, w, bank)]).reshape(-1, 16)
    normal = x.T @ x + np.eye(16) * np.square(x).sum() / 16
    np.testing.assert_allclose(normal @ params[:, [1, 3]], x.T @ y.reshape(-1, 2), atol=1.e-11)
    full = encode(ids, w, bank, params)[0]
    one = encode(ids[21:22], w[21:22], bank, params)[0]
    for k in full:
        np.testing.assert_array_equal(full[k][21], one[k][0])
