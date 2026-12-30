"""Exercise stable rankings, asymmetric ties and exact flip limits."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1216_companions import transfer
from l1246_intervene import metrics
from l1305_marginflow import eligible, prefixes, radius, row


def test_strict_boundary():
    m = np.array([1., -1., 0., 0., .5])
    r = np.array([1., 1., 0., .5, .4])
    np.testing.assert_equal(eligible(m, r), [True, False, False, True, False])


def test_extremal_actions():
    ids = np.arange(64)[::-1]
    w = np.ones(64)
    z = np.random.default_rng(17).integers(-2, 3, size=(7, 64))
    exact = [v @ transfer(ids, w, v)[0] for v in z]
    np.testing.assert_equal(radius(ids, w, z), exact)
    np.testing.assert_equal(radius(ids, w, -z), exact)


def test_prefix_ties_and_long_lists():
    rng = np.random.default_rng(9)
    for n in (2, 8, 10, 11, 29):
        s = rng.integers(4, size=(n, 4, 7))
        y = rng.integers(4, size=n)
        v = prefixes(s, y)
        baseline = metrics(s.reshape(n, -1), y)[:, 1].reshape(4, 7)
        np.testing.assert_allclose(v[..., 0] - v[..., 1], baseline - baseline[:, -1:], atol=1.e-12)
        assert not prefixes(s, y * 0).any()


def test_uniform_list():
    y = np.ones(3, dtype=int)
    s = np.zeros((3, 4, 7))
    old = metrics(s.reshape(3, -1), y).reshape(4, 7, 2)
    out = row(np.arange(64), np.ones(64), np.zeros((3, 64)), y,
              np.zeros((3, 4)), np.zeros((7, 64)), old)
    assert not any(t.any() for t in out.values())
