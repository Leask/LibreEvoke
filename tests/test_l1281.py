"""Projection, antipodal pairing, integer scoring and threshold checks."""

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
from l1281_solidangle import decode, directions, record, sample, screen


def test_directions():
    params = np.random.default_rng(28).normal(size=(6, 5))
    sphere, plane, normal = directions(params, 512, 0, 12)
    np.testing.assert_array_equal(directions(params, 16, 0, 12), np.stack([sphere, plane, normal])[:, :16])
    np.testing.assert_allclose(normal @ params[:, [1, 4]], 0., atol=1.e-12)
    np.testing.assert_allclose((plane * normal).sum(1), 0., atol=1.e-12)
    for v in (sphere, plane, normal):
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.)
        assert ((sphere * v).sum(1) > 0.).all()


def test_rank_deficiency():
    with pytest.raises(Exception, match='Degenerate plane'):
        directions(np.ones((6, 5)), 5, 0, 12)


def test_zero_and_negative_counts():
    values = np.array([[0, 1, 5, 8, 3, 6]], dtype=np.int8)
    np.testing.assert_array_equal(decode(values)[0], [[0, 0, 0], [1, 1, 3], [0, -1, 3]])


def test_same_axis_and_mirror():
    ctrl = dict(base=[2, 1, 9], raw=[2, 3, 8], bands=[3, 2, 7])
    v = np.array([[[4, 4, 10], [3, 4, 10]], [[2, 2, 11], [4, 4, 9]], [[3, 4, 8], [3, 3, 8]]])
    flags = screen(v, ctrl)
    np.testing.assert_array_equal(flags, [[1, 1, 0, 1, 1], [1, 1, 1, 0, 1], [1, 0, 0, 0, 0]])
    np.testing.assert_array_equal(flags, screen(v[:, ::-1], ctrl))


def test_allocations_match_scalar():
    rng = np.random.default_rng(1281)
    ids = np.stack([rng.permutation(64) for _ in range(6)])
    w = rng.uniform(.01, .2, ids.shape).astype('e').astype(float)
    x, diff = rng.normal(size=(6, 64, 6)), rng.normal(size=(6, 3, 64))
    axes = rng.normal(size=(19, 6))
    mass = np.array([abs(transfer(k, v, v)[0]).sum() for k, v in zip(ids, w, strict=True)])
    rows = sample(ids, w, x, axes, diff, mass)
    for j, beta in enumerate(axes):
        priority = np.rint((x @ beta) * 2 ** 32)
        delta = np.stack([transfer(i, v, z)[0] for i, v, z in zip(ids, w, priority, strict=True)])
        np.testing.assert_array_equal(rows[j, 0], record(w + delta, diff))
        np.testing.assert_array_equal(rows[j, 1], record(w - delta, diff))
