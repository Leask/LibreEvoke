"""Exercise equal breakpoints and scalar endpoints."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1265_blendbound import bound


def test_joint_conflict_and_impossible():
    s = np.array([1., -2., 0., -1., 0., 1.])
    l = np.array([-1., 2., 0., -1., 1., 0.])
    full = np.ones(len(s), dtype=bool)
    np.testing.assert_array_equal(bound(s, l, full), [3, 6, 2, 1, 1])
    keep = np.array([True, False, False, False, True, True])
    np.testing.assert_array_equal(bound(s, l, keep), [3, 3, 0, 0, 0])
    assert not bound(s[:0], l[:0], keep[:0]).any()


def test_sweep_matches_dense_enumeration_on_grid():
    rng = np.random.default_rng(1265)
    # All nonzero crossings lie in [1/5, 5] at spacing >= 1/25.
    for _ in range(25):
        s, l = rng.integers(-5, 6, (2, 32))
        want = rng.integers(0, 2, len(s)).astype(bool)
        score = s * 100 + np.arange(601)[:, None] * l
        wins = score > 0
        maximum, correct, impossible, conflict, ahead = bound(s, l, want)
        assert maximum == wins.sum(1).max()
        assert correct == want.sum()
        assert impossible == (want & ~wins.any(0)).sum()
        assert conflict == correct - impossible - wins[:, want].sum(1).max()
        assert ahead == int(correct > maximum)
