"""Check batched transfer, paired resampling and decision boundaries."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1205_pairedcurve import train
from l1216_companions import transfer
from l1217_oddpair import reflected
from l1220_pairnoise import decision, distance, grid, resample


def test_grid_ties_zero_and_fp16():
    rng = np.random.default_rng(1220)
    ids = np.stack([rng.permutation(64) for _ in range(20)])
    w = rng.uniform(.01, .4, ids.shape).astype('e').astype(float)
    w[0] = 2. ** -24
    f = rng.integers(-1, 2, (*w.shape, 3)).astype(float)
    b = np.array([1., 0., -1.])
    batch = grid(ids, w, f)(b)
    single = np.stack([transfer(*r)[0] for r in zip(ids, w, f @ b, strict=True)])
    assert np.array_equal(batch, single)
    assert distance(batch, single) == 0.
    assert distance(batch, -single) == pytest.approx(.95)


def test_pairs_remain_together():
    raw = np.random.default_rng(1220).normal(size=(6, 2, 4))
    ix = np.array([1, 1, 0, 2, 4, 2])
    beta = resample(reflected(raw), ix)
    expected = train(reflected(raw[ix]), np.ones(12))[0]
    assert np.array_equal(beta, expected)


def test_no_market_selection():
    a = dict(median=.2, p95=.3, switch=.2)
    b = dict(median=.1, p95=.2, switch=.3)
    assert decision(dict(es=a, jp=b)) == 'unresolved'
    assert decision(dict(es=a, jp=a)) == 'variance'
    assert decision(dict(es=b, jp=b)) == 'market'
    assert decision(dict(es=b, jp=dict(b, switch=.2))) == 'unresolved'
