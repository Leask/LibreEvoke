"""Test signed credit and independent encoding."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1249_credit import ARMS, describe, encode, fit, targets


def test_opposite_half_only_and_zero_fallback():
    b = np.zeros((1, 2, 64, 2))
    b[0, 0, 3, 0] = 4.
    v = np.ones((1, 2, 6, 4))
    v[:, :, 0, 2:] = 0.
    y, credit = targets(b, v)
    assert credit.tolist() == [[-1., 0.]]
    assert y['signed'][0, 3] == -.5
    assert y['unsigned'][0, 3] == .5
    assert not y['placebo'].any()
    v[:, :, :, :2] = 42.
    assert np.array_equal(targets(b, v)[0]['signed'], y['signed'])


def test_features_isolated_and_control_mask():
    rng = np.random.default_rng(1)
    keys = np.arange(128).reshape(2, 64)
    w = rng.uniform(.1, .3, keys.shape).astype('e').astype(float)
    model = (rng.normal(size=(128, 8)), *rng.uniform(.1, 2., (3, 128)), None)
    bank = rng.random((128, 3))
    x = describe(keys, w, model, bank)
    assert np.array_equal(x[:1], describe(keys[:1], w[:1], model, bank))
    b = rng.normal(size=(2, 2, 64, 2))
    y = targets(b, rng.random((2, 2, 6, 4)))[0]
    p = fit(x, y)
    assert not p['static'][8:].any()
    a = encode(keys, w, x, p)
    assert set(a) == set(ARMS)
    assert np.array_equal(a['reverse'], -a['signed'])
    assert np.array_equal(abs(a['signed']).sum(1), abs(a['raw']).sum(1))
    assert np.array_equal(a['signed'][:1], encode(keys[:1], w[:1], x[:1], p)['signed'])
