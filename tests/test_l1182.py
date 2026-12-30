"""Tests for eligibility and indirect direction reconstruction."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1182_eligible import separate, split


def test_unmapped_is_neither_source():
    slot = np.array([0, -1, 0, 1])
    peak = np.array([True, False, False, True])
    pos = np.array([3, 1, 2, 0])
    r = np.array([[1., 0.], [40., 50.], [3., -1.], [-2., 1.]])
    direct, info = separate(slot, pos, peak, r)
    np.testing.assert_array_equal(direct, r * np.array([1, 0, 0, 1])[:, None])
    assert info == dict(all=[3, 2], direct=[2, 1], mass=[.5, .5])


def test_split_matches_direct_refit_with_common_center():
    from l1173_sloteffect import center, fit
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(182)
    doc = csr_matrix(rng.uniform(.5, 1., size=(3, 6)))
    token = np.repeat(np.arange(9), 2)
    owner = np.repeat(np.arange(3), 3)
    h = rng.normal(size=(9, 12))
    pos = np.arange(12)
    d = rng.normal(size=(12, 8))
    train = np.array([True, True, False])
    mask = np.tile([[1.], [0.]], (6, 1))

    def estimate(reward):
        _, coef = center(doc, token, owner, pos, reward)
        return fit(h, owner, coef, train, 182)

    direct = estimate(d * mask)
    unit, stats = split(*estimate(d), *direct)
    np.testing.assert_allclose(unit, estimate(d * (1. - mask))[0], atol=1.e-12)
    assert len(stats['cosine']) == 8
