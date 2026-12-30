"""Sample visibility checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l158_span import coverage, sample, strata


def test_only_finite_candidates():
    eligible = np.arange(30) % 3 == 0
    seed = np.random.default_rng(10)
    for n in [0, 3, 10]:
        keep = sample(eligible, n, seed)
        assert keep.sum() == n and not (keep & ~eligible).any()


def test_orthogonal_and_parallel_directions():
    x = np.array([[0., 0.], [1., 0.], [2., 0.], [0., 1.], [1., 1.], [2., 1.]])
    pairs = np.array([[3, 4], [3, 0], [4, 4]])
    support = coverage(x, np.arange(6) < 3, pairs)
    np.testing.assert_allclose(support, [2. / 2.05, 0., 0.])
    np.testing.assert_allclose(support, coverage(7. * x + 1., np.arange(6) < 3, pairs[:, ::-1]))


def test_strata_uses_both_sides():
    s = np.array([[1., -1.], [1., 1.]])
    t = np.array([[1., 1.], [-1., 1.]])
    h = np.array([[.5, .7], [.3, .8]])
    scores = strata(dict(teacher=t, learned=t, lexical=s), h, np.array([0, 0]))
    assert scores['both']['scores']['learned'][0] == 1
    assert scores['other']['scores']['learned'][0] == 0
    assert scores['low']['spoiled'] == scores['high']['recovered'] == 1
