"""Check discrete allocation, label independence and acceptance controls."""

from itertools import product
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csc_matrix

from l1216_companions import transfer
from l1304_slotprice import ARMS, FIELDS, allocate, prices, promote, take, variance


def test_exact_discrete_optimum():
    rng = np.random.default_rng(84)
    for _ in range(24):
        ids, cap = np.arange(5), np.array([3, 0, 2, 1, 3])
        v, p = rng.normal(size=5), rng.uniform(.5, 2., size=5)
        count = take(ids, cap, v, p, 5)

        def utility(n):
            return n @ v - .5 * (np.square(n) * p / np.maximum(cap, 1)).sum()

        feasible = (np.array(t) for t in product(*(range(i + 1) for i in cap)) if sum(t) == 5)
        assert (count <= cap).all() and count.sum() == 5
        assert utility(count) == pytest.approx(max(map(utility, feasible)))


def test_equal_movement_and_id_ties():
    ids = np.arange(64)[::-1]
    w = np.ones(64)
    z = np.tile(np.arange(4.), 16)
    step = transfer(ids, w, z)[0]
    price = prices(ids[None], np.ones((2, 64)))[0]
    moves = allocate(ids, w, z, price, step)
    np.testing.assert_equal(moves[0], moves[4])
    other = allocate(ids[::-1], w, z[::-1], price, step[::-1])
    np.testing.assert_equal(moves, other[:, ::-1])
    assert np.linalg.norm(moves[0]) < np.linalg.norm(step)


def test_absent_zeros_and_permutation():
    raw = np.array([[0., 1., 3.], [0., 0., 3.], [1., 0., 3.]])
    np.testing.assert_allclose(variance(csc_matrix(raw)), raw.var(0), atol=1.e-14)
    ids = np.tile(np.arange(64), (2, 1))
    value = prices(ids, np.stack([np.zeros(64), np.arange(64.)]))
    assert (value[:, 0] == 1.).all()
    np.testing.assert_equal(np.sort(value[:, 1]), np.sort(value[:, 4]))


def test_no_credit_for_low_variance_alone():
    table = {k: {f: float(k in ('a', 'b')) for f in FIELDS} for k in ARMS}
    assert promote(table)
    table['fake_b']['ndcg'] = 1.
    assert not promote(table)
