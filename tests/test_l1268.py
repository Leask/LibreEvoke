"""Check independent coordinate features, fitted parameters and exact actions."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1268_coordfit import FITS, blocks, encode, fit


def fixture():
    rng = np.random.default_rng(1268)
    bank = rng.normal(size=(91, 16))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    ids = np.stack([rng.permutation(91)[:64] for _ in range(70)])
    w = rng.uniform(.05, .5, ids.shape).astype('e')
    y = rng.normal(size=(70, 64, 2))
    return ids, w, bank, y


def test_no_self_or_batch_terms():
    ids, w, bank, _ = fixture()
    for ix, v, u in blocks(ids, w, bank):
        for i in (0, 13, 63):
            keep = np.arange(64) != i
            ref = np.average(v[0, keep], axis=0, weights=w[ix][0, keep].astype(float))
            np.testing.assert_allclose(u[0, i], ref, atol=1.e-14)


def test_coordinate_normal_equations():
    ids, w, bank, y = fixture()
    params = fit(ids, w, bank, y)
    assert params.shape == (16, len(FITS))
    x = np.concatenate([v * u for _, v, u in blocks(ids, w, bank)])
    x = (x - x.mean(1, keepdims=True)).reshape(-1, 16)
    res = x @ params[:, [0, 4]] - y.reshape(-1, 2)
    gradient = x.T @ res + np.square(x).sum() / 16 * params[:, [0, 4]]
    np.testing.assert_allclose(gradient, 0., atol=1.e-11)
    cos = x.sum(1)
    expected = cos @ y[:, :, 0].ravel() / (2. * (cos @ cos))
    np.testing.assert_allclose(params[:, 3], expected, atol=1.e-12)


def test_same_query_across_blocks():
    ids, w, bank, y = fixture()
    params = fit(ids, w, bank, y)
    batch, _ = encode(ids, w, bank, params)
    one, _ = encode(ids[-1:], w[-1:], bank, params)
    for k in batch:
        np.testing.assert_array_equal(one[k][0], batch[k][-1])
    np.testing.assert_array_equal(batch['coord'], -batch['reverse'])
