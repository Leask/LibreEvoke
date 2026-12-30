"""Verify source partitioning and shared residual training."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l1147_cone import direction
from l1149_sourcesafe import blocks, partition, screen, solve, train


def test_matches_exhaustive_small_problem():
    rng = np.random.default_rng(149)
    for _ in range(8):
        gradients = rng.normal(size=(6, 11))
        step, worst, gap = solve(gradients)
        goal, gain = direction(gradients)
        assert np.allclose(step, goal, atol=1.e-6)
        assert worst == pytest.approx(gain, abs=1.e-6) and gap <= 1.e-6


def test_bottleneck_with_correlated_gradients():
    g = np.vstack([np.tile([1., 0.], (23, 1)), [-1., 1.]])
    assert solve(g)[1] > .3
    assert solve(g, True)[1] < 0.
    v, _, _ = solve(np.vstack([g, [-1., 0.]]))
    assert not v.any()


def test_shared_input_detected():
    matrix = sparse.csr_matrix(np.array([[1., 1.], [1., 0.]]))
    groups = [(np.array([j]), []) for j in range(2)]
    with pytest.raises(ValueError):
        partition(matrix, torch.eye(2), groups)


def test_train_without_target():
    rows = np.arange(10).reshape(5, 2)
    owners = np.repeat(np.arange(5), 2)
    db = dict(ordinary=rows, dual=rows, group=owners, links=np.arange(5), block=owners)
    groups, weight = blocks(db, dict(agree=(rows,)), owners == 4)
    assert weight.shape == (4, 6) and np.allclose(weight, .25)
    mat = sparse.eye(10, format='csr')[:, :8]
    y = np.arange(10, dtype=float)

    def update():
        return train(torch.eye(8), np.zeros(8), mat, y, groups, weight, 1., False,
                     np.zeros(8), steps=4)

    x, r = update()
    assert np.all(np.array(r['loss'][-1]) < r['loss'][0])
    assert np.allclose(r['pooled_end'], r['loss'][0])
    y[-2:] = [-200., 300.]
    assert np.array_equal(x, update()[0])


def test_no_promotion_through_one_tie():
    table = dict(arms={x: [[.5] * 3] * 2 for x in ('lexical', 'shared', 'soft')})
    result = screen(dict(dual=table, ordinary=table, agree=table))
    assert not result['soft'] and result['agree']
