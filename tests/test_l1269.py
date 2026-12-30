"""Test block deletion against complete training without the deleted query."""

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
from l1269_wholeout import solve


def fixture():
    rng = np.random.default_rng(1269)
    bank = rng.normal(size=(91, 16))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    ids = np.stack([rng.permutation(91)[:64] for _ in range(70)])
    w = rng.uniform(.05, .5, ids.shape).astype('e')
    y = rng.normal(size=(70, 64, 2))
    return ids, w, bank, y


def test_all_rows_match_refit():
    ids, w, bank, y = fixture()
    state = solve(ids, w, bank, y)
    xs = np.concatenate([design(v, u, 'coord') for _, v, u in blocks(ids, w, bank)])
    ridge = state['ridge']
    for i in range(len(ids)):
        keep = np.arange(len(ids)) != i
        x = xs[keep].reshape(-1, 16)
        beta = np.linalg.solve(x.T @ x + ridge * np.eye(16), x.T @ y[keep].reshape(-1, 2))
        np.testing.assert_allclose(state['whole'][i], xs[i] @ beta, rtol=0., atol=1.e-12)
    assert 0. < state['leverage'].sum() < 16.


def test_own_labels_do_not_contribute():
    ids, w, bank, y = fixture()
    before = solve(ids, w, bank, y)
    y[42] *= -3.
    after = solve(ids, w, bank, y)
    np.testing.assert_allclose(before['whole'][42], after['whole'][42], rtol=0., atol=1.e-12)
    assert not np.allclose(before['seen'][42], after['seen'][42])
    assert not np.allclose(before['whole'][41], after['whole'][41])


def test_zero_response():
    ids, w, bank, y = fixture()
    for k in ('whole', 'seen', 'param'):
        assert not solve(ids, w, bank, y * 0.)[k].any()
