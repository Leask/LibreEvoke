"""Check matched selection, source attribution and strict ranks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l1123_sources import catalog, design, excess, sample, summary


def test_unbiased_contrast_by_enumeration():
    from itertools import combinations

    x = np.random.default_rng(123).normal(size=(6, 6, 13))
    for axis in [0, 1]:
        z = np.moveaxis(x, axis, 0)
        cross = [np.square(a - b).mean() for a in z[:3] for b in z[3:]]
        within = [np.square(a - b).mean() for g in [z[:3], z[3:]] for a, b in combinations(g, 2)]
        c, w = np.mean(cross), np.mean(within)
        np.testing.assert_allclose(excess(x, axis), [c, w, c - w], atol=1.e-13)
    assert excess(np.tile([1., 0., 1., 0.], (6, 1)), 1)[2] < 0.


def test_sources_and_draw_replay():
    keys = np.column_stack([np.repeat(np.arange(5), 2), np.arange(10)])
    db = dict(block=keys[:, 0], ordinary=np.arange(10).reshape(-1, 2))
    np.testing.assert_array_equal(catalog(db, keys, 1, 1)[0], [0, 1])
    pool, indices = catalog(db, keys, 1, 0)
    np.testing.assert_array_equal(indices, [2, 3, 4])
    a, h = sample(pool, 4, 1, 0, 0, 0)
    assert h == sample(pool, 4, 1, 0, 0, 0)[1]
    assert len(set(a)) == 4 and a.min() >= 4


def test_grouping_counts_wins_not_mean_scores():
    z = np.ones((6, 6, 4))
    z[:, :, [1, 3]] = 0.
    z[:1, :, 0] = -10.
    z[3:, :, 2] = 0.
    out = summary(z, np.array([1., 0., 1., 0.]), np.arange(4)[None],
                  np.zeros(4, int), np.array([3]))
    assert out['means']['AA'][0][0] == pytest.approx(2 / 3)
    assert out['means']['BA'][0][0] == 0.
    assert out['win']['labels'][2] == pytest.approx(0.)
    assert out['lexical'][0][0] == 1


def test_hit_design_only_reads_training_statistics():
    x = csr_matrix([[1., 0.], [2., 1.], [5., 1.]])
    row = np.array([0, 1, 1])
    hit = row, np.array([0, 0, 1]), np.ones(3), np.array([1., 2., 1.])
    z, codes = design(x, [0], hit, 2, x[[1]])
    np.testing.assert_array_equal(z.sum(1), [1., 3.])
    assert list(codes) == [8, 1]
