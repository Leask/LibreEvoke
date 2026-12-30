"""Verify one-sided derivatives, loss decomposition and pooling."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1148_chord import diagnose, parts, summary


def test_ties_use_directional_derivative():
    start = np.array([[0., 0.], [0., 0.]])
    target = np.array([[1., -2.], [-2., 1.]])
    effects = parts(start, target)
    np.testing.assert_allclose(effects[:, 0], 1.)
    np.testing.assert_allclose(effects[:, 2], 0.)
    assert (effects[:, 1] > 0.).all()


def test_switch_and_gain():
    start = np.array([[0., 1.], [-2., -1.], [.3, .4]])
    end = np.array([[1., -1.], [1., .5], [.1, 0.]])
    terms = parts(start, end)
    assert terms[0, 0] < 0. < terms[0, 3]
    assert terms[0, 2] == pytest.approx(1.)
    np.testing.assert_allclose(terms[:, :3].sum(1), terms[:, 3])
    s = diagnose(start, end, start, np.ones((3, 2)) / 3, np.arange(3))
    assert s['gain'] == s['drop'] == 1 and s['changed_links'] == 2
    assert s['mean'][0][4] == 0.


def test_score_chord_convex_bound():
    rng = np.random.default_rng(148)
    z = rng.normal(size=(100, 2))
    dz = rng.normal(size=(100, 2))
    z[:30, 0] = z[:30, 1]
    slopes = parts(z, z + dz)[:, 0]
    for t in (1.e-7, .1, 1., 3.):
        y = parts(z, z + t * dz)
        assert (y[:, 3] >= t * slopes - 1.e-12).all()
        if t == 1.e-7:
            np.testing.assert_allclose(y[:, 3] / t, slopes, atol=2.e-7)


def test_disjoint_pooling_against_one_pass():
    links = np.array([1, 1, 1, 2, 3, 4, 4, 5])
    z = np.arange(-5, 3, dtype=float)[:, None]
    end = 1. - z

    def calc(rows):
        ids, ix, n = np.unique(links[rows], return_inverse=True, return_counts=True)
        w = np.column_stack([np.full(len(ix), 1. / len(ix)), 1. / (n[ix] * len(ids))])
        return diagnose(z[rows], end[rows], None, w, links[rows])

    direct = calc(slice(None))
    merge = summary([calc(slice(0, 4)), calc(slice(4, None))])
    np.testing.assert_allclose(direct['mean'], merge['mean'], atol=1.e-14)
    for k, s in direct['spread'].items():
        for name, x in s.items():
            np.testing.assert_allclose(x, merge['spread'][k][name], atol=1.e-14)
