"""Verify leave-one-out and sign calibration against literal loops."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1225_votecohere import ARMS, distribution, inspect, report


def test_nonexposed_training_rows_are_not_removed():
    y = np.array([[1., 0.], [0., 0.]])
    pred = np.array([[2., 1.], [-1., 1.]])
    assert report(y, pred, -pred) == dict(fit=1., loo=-1., transfer=-1., self_only=1.)


def test_reference_recomputes_every_omission():
    rng = np.random.default_rng(22)
    y = rng.integers(-1, 2, (7, 13)).astype(float)
    pred = rng.normal(size=y.shape)
    flip = 2 * rng.integers(2, size=(130, len(y))) - 1
    for sign, values in zip(flip, distribution(y, pred, flip), strict=True):
        s = sign[:, None]
        fit = ((s * y) * np.sign((s * pred).sum(0))).sum() / len(y)
        loo = np.mean([t @ np.sign(np.delete(s * pred, i, axis=0).sum(0)) for i, t in enumerate(s * y)])
        assert np.allclose(values, [fit, loo])


def test_self_agreement_is_not_consensus():
    y = np.eye(13)
    arms = {k: y for k in ARMS}
    r, _ = inspect(arms, arms, 42, 128)
    free = r['rows']['free']
    assert free['fit'] == free['self_only'] == 1.
    assert free['loo'] == 0. and not free['signal']
