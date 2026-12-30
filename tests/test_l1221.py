"""Calibrate conditional overlap, exclusion and negative controls."""

from itertools import combinations
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1221_excess import columns, compare, residual


def test_null_by_enumeration():
    rng = np.random.default_rng(1221)
    x = rng.integers(2, size=(8, 7))
    x[:, 0], x[:, 1] = 0, 1
    u, v = residual(x)
    for j, col in enumerate(x.T):
        hit = x.sum(1) - col
        vals = np.array([sum(hit[list(ix)]) for ix in combinations(range(8), int(col.sum()))])
        for feature, direction in [(u, col), (v, np.roll(col, 4))]:
            z = ((direction @ hit) - vals.mean()) / vals.std() if vals.std() else 0.
            assert feature[j] == pytest.approx(z)


def test_encoding_excludes_peer_and_uses_one_query_only():
    rng = np.random.default_rng(1221)
    ids = np.stack([rng.permutation(160)[:64] for _ in range(12)])
    w = rng.uniform(.1, .8, ids.shape).astype('e').astype(float)
    training = columns(ids, ids, w, True)
    solo = columns(ids[:1], ids[2:], w[:1], False)
    for k in training:
        assert np.array_equal(training[k][0], solo[k][0])
    assert not np.array_equal(training['full'], training['shifted'])


def test_old_control_tie_blocks_advance():
    lower = dict(wins=1, net=0, private=2)
    candidate = dict(wins=2, net=1, private=2)
    prior = dict(mass=.049, scores=dict(base=lower, full=candidate))
    info = dict(mass=.049, scores=dict(base=lower, full=candidate, shifted=lower))
    compare(info, prior)
    assert not info['passed'] and not info['gate']['prior_full']
