"""Test slot leverage, signed controls and held family isolation."""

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
from l1250_influence import choose
from l1257_slotmix import MASKS, moves, priorities, row, summarize


def test_signed_cancellation_and_allocation():
    rng = np.random.default_rng(21)
    t = rng.normal(size=(8, 64))
    u, _ = np.linalg.qr(rng.normal(size=(2, 64, 10)))
    order = rng.permutation(64)
    a = priorities(t, u, order)
    assert a.shape == (132, 64)
    for j, start in enumerate((2, 67)):
        p = u[j] @ u[j].T
        for r in range(64):
            s = MASKS[r, order]
            q = s[:, None] * p * s[None, :]
            np.testing.assert_allclose(a[start + r], t[2] + q @ (t[0] - t[2]), atol=1.e-12)
        np.testing.assert_allclose(a[start:start + 64].mean(0), a[start + 64], atol=1.e-12)
    keys = rng.permutation(64)
    w = rng.uniform(.1, .3, 64).astype('e').astype(float)
    raw = transfer(keys, w, w)[0]
    a[1] = 0.
    calculated = moves(keys, w, raw, a)
    for actual, g in zip(calculated[:-2], a, strict=True):
        assert np.array_equal(actual, choose(keys, w, raw, g))


def test_same_leverage_and_isolation():
    rng = np.random.default_rng(13)
    teacher = rng.normal(size=(2, 8, 64))
    u = np.broadcast_to(np.eye(64)[:, :10], (2, 64, 10))
    ids = np.arange(64)
    w = rng.uniform(.1, .3, 64).astype('e').astype(float)
    raw = transfer(ids, w, w)[0]
    docs = rng.normal(size=(12, 64))
    grade = np.arange(12) % 4
    ref, anchor = row(ids, w, raw, docs, grade, u, teacher, ids)
    assert (ref[:, 2:132] == ref[:, 2:3]).all()
    grade[1::2] = 0
    teacher[1] *= -1.
    other, control = row(ids, w, raw, docs, grade, u, teacher, ids)
    assert np.array_equal(control[0], anchor[0])
    assert np.array_equal(ref[0, :, :2], other[0, :, :2])


def test_mask_reduction():
    v = np.arange(134.)[None, :, None]
    expected = [0, 1, 2, 34, 66, 67, 99, 131, 132, 133]
    np.testing.assert_array_equal(summarize(v).ravel(), expected)
