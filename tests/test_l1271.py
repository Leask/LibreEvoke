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
from l1271_nullmask import encode, learn, optimize, oracle, prepare


def fixture():
    rng = np.random.default_rng(1271)
    bank = rng.normal(size=(91, 16))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    ids = np.stack([rng.permutation(91)[:64] for _ in range(70)])
    w = rng.uniform(.05, .5, ids.shape).astype('e')
    y = rng.normal(size=(70, 64, 2))
    return ids, w, bank, y


def test_no_penalty_for_missing_only():
    ids, w, bank, y = fixture()
    y[::3] = 0.
    h = y[:, :, [0, 0, 1]]
    choose = oracle(ids, w)
    best, active = prepare(h, choose)
    assert not active[::3, 0].any()
    assert active[:, 1].all()
    np.testing.assert_array_equal(active[:, 2], active[:, 0])
    assert not best[::3].any()
    rng = np.random.default_rng(1271)
    s = rng.normal(size=h.shape)
    s[:, :, 1] = s[:, :, 0]
    losses = ((2 * s - h) * (choose(2 * s - h) - best)).sum(1)
    np.testing.assert_allclose(losses[:, 0], losses[:, 1])
    assert (losses[::3, 1] > 0.).all()


def test_primal_and_best():
    ids, w, bank, y = fixture()
    y[::5] = 0.
    x = np.concatenate([design(v, u, 'coord') for _, v, u in blocks(ids, w, bank)])
    h = y[:, :, [0, 0, 1]]
    choose = oracle(ids, w)
    best, active = prepare(h, choose)
    beta, cert = optimize(x, h, choose, limit=12)
    s = x @ beta
    cost = ((2 * s - h) * (choose(2 * s - h) - best)).sum(1)
    objective = (cost * active).mean(0) + .5 * np.square(beta).sum(0) / len(beta)
    np.testing.assert_allclose(objective, cert['trace'][:, 1].min(0))
    np.testing.assert_allclose(cert['penalty'], (cost[:, 0] * ~active[:, 0]).mean())
    assert (cert['trace'][-1, 0] <= objective + 1.e-10).all()
    assert (objective <= cert['trace'][0, 1] + 1.e-10).all()


def test_identical_if_every_label_observed():
    ids, w, bank, y = fixture()
    params, info, cert = learn(ids, w, bank, y)
    np.testing.assert_allclose(params[:, 0], params[:, 2])
    assert info['penalty'] == 0.
    assert (cert['weight'] >= 0.).all()


def test_zero_model_is_raw_not_an_id_prior():
    ids, w, bank, _ = fixture()
    actions, _ = encode(ids, w, bank, np.zeros((16, 5)))
    np.testing.assert_array_equal(actions['skip'], actions['raw'])
