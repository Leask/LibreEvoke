"""Check exact counts under tied, coupled and negative outcomes."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1227_signlift import distribution, table


def test_coupled_private_and_strict_signs():
    m = np.array([[1., -1.], [-1., 1.]])
    own = np.array([[[1., 1.], [0., 0.]], [[-1., 0.], [-1., 1.]]])
    assert table(m, own).tolist() == [[[0, 0, 2], [1, 1, 3], [0, -1, 0], [0, 0, 1]]]
    assert not table(m * 0., own)[:, :, :2].any()


def test_four_ways_keep_multiplicity():
    x = np.array([[1, 0, 0, -1]] * 3)
    r = distribution(x, 1)
    assert r['actual'] == 3 and r['upper'] == 1 / 64 and r['mean'] == 0.
    assert r['q95'] == 2 and r['above'] and r['perturbation'] == -1
    assert r['mobile'] == r['high'] == -r['low'] == 3


def test_large_invariant_count():
    r = distribution(np.full((404, 4), -1), -404)
    assert r['upper'] == 1. and not r['above'] and r['mobile'] == 0
    assert r['q95'] == r['mean'] == -404


def test_compare_cartesian_product():
    from itertools import product

    x = np.array([[0, 2, 2, 1], [1, 0, 1, 3], [2, 3, 4, 0], [4, 3, 2, 1]])
    totals = sorted(map(sum, product(*x)))
    r = distribution(x, 0)
    assert r['upper'] == np.mean(np.array(totals) >= x[:, 0].sum())
    assert r['q95'] == totals[243] and r['orientation'] == sum(x[:, 0]) - np.mean(totals)
