"""Tests for blockwise label influence."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1156_projection import project
from l1159_influence import bounded, decompose, diagonal


def test_against_explicit_kernel():
    rng = np.random.default_rng(159)
    x = rng.normal(size=(24, 4))
    g = rng.normal(size=x.shape)
    train = np.arange(24) < 20
    g[~train] = 0.
    owner = np.arange(24) // 2
    link = owner // 5
    base, info, matrix, _ = project(x, g, train)
    actions, stats, error = decompose(x, g, train, owner, link, matrix, info)
    assert error < 1.e-10
    np.testing.assert_allclose(actions['full'], base)
    t = x - info['mean']
    gram = t[train].T @ t[train] + info['penalty'] * np.eye(4)
    left = np.linalg.solve(gram, t.T).T
    kernel = left @ t.T
    for ids in [owner, link]:
        inside = kernel * (ids[:, None] == ids[None, :])
        np.testing.assert_allclose(diagonal(left, t, g, ids, train), inside @ g, atol=1.e-11)
    external = (kernel * (link[:, None] != link[None, :])) @ g
    step = bounded(external, info['rms'])
    np.testing.assert_allclose(actions['external'][train], step[train], atol=1.e-11)
    assert not actions['external'][~train].any()
    assert np.isclose(sum(v['dot'] for v in stats.values()), 1.)


def test_independent_block_removal():
    x = np.eye(4)
    ids = np.repeat(np.arange(2), 2)
    z = np.arange(16, dtype=float).reshape(4, 4)
    take = np.ones(4, dtype=bool)
    value = diagonal(x, x, z, ids, take)
    np.testing.assert_array_equal(value, z)
