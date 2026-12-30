"""Teacher projection checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l157_project import PAIRS, assignment, differences, measure, pick, project


def test_training_projection_invariant_to_held_values():
    rng = np.random.default_rng(33)
    x = rng.random((11, 6))
    s = x.sum(1)
    t = rng.random(11)
    keep = np.arange(11) >= 3

    def solve():
        return project(x, s, t, keep, np.random.default_rng(5))

    original = solve()
    t[:3] = np.nan
    x[:3] = -200.
    np.testing.assert_array_equal(solve(), original)
    t[keep] = 10. + 6. * t[keep]
    np.testing.assert_allclose(solve(), original)


def test_two_family_exclusion():
    q = np.ones(4)
    x = np.random.default_rng(10).random((10, 4))
    base = x.sum(1)
    t = base[::-1].copy()
    bucket = np.arange(10) % 4
    ix = np.array([[0, 1, 5, 4]])
    k = pick(bucket, ix)[0]
    assert PAIRS[k] == (0, 1)
    a, n = measure(q, x, base, t, bucket, 77)
    assert n[k] == 4
    t[bucket < 2] *= -5.
    b, _ = measure(q, x, base, t, bucket, 77)
    for key in ('learned', 'free', 'shuffled'):
        np.testing.assert_equal(differences(a, ix, bucket)[key], differences(b, ix, bucket)[key])
    assert not np.allclose(a['inside'], b['inside'])


def test_no_signal_no_move():
    assert assignment(np.array([5, 6, 5]), 13)[0] == assignment(np.array([5, 6, 5]), 13)[2]
    x = np.ones((4, 3))
    s = np.arange(4.)
    out, _ = measure(np.ones(3), x, s, -s, np.arange(4), 2)
    np.testing.assert_equal(out['inside'], s)
    np.testing.assert_equal(out['learned'][:, 0], s)
