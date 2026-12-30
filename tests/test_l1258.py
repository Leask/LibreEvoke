"""Test per-atom regression and independent query encoding."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1258_atomridge import encode, fit, predict


def test_against_primal_and_single_query():
    rng = np.random.default_rng(258)
    ids = np.stack([rng.choice(80, 64, replace=False) for _ in range(20)])
    y = rng.normal(size=(20, 64, 2))
    params, _, _ = fit(ids, y)
    query = np.stack([rng.choice(80, 64, replace=False) for _ in range(3)])
    out = predict(query, params)
    np.testing.assert_array_equal(out[2:], predict(query[2:], params))
    for slot, atom in enumerate(query[0]):
        rows, cols = np.where(ids == atom)
        v = y[rows, cols]
        target = np.column_stack([v, np.roll(v[:, 0], len(rows) // 2)])
        x = np.eye(80)[ids[rows]].sum(1) / np.sqrt(63)
        test = np.eye(80)[query[0]].sum(0) / np.sqrt(63)
        test -= x.mean(0)
        x -= x.mean(0)
        b = np.linalg.solve(x.T @ x + np.eye(80), x.T @ (target - target.mean(0)))
        intended = test @ b
        np.testing.assert_allclose(out[0, [0, 3, 4], slot], intended, atol=1.e-11)
        assert abs(out[0, 1, slot] - target[:, 0].mean()) < 1.e-12


def test_intercept_does_not_change_deviation():
    ids = np.stack([np.arange(i, i + 64) for i in range(8)])
    target = np.random.default_rng(9).normal(size=(8, 64, 2))
    a = predict(ids, fit(ids, target)[0])
    b = predict(ids, fit(ids, target + ids[:, :, None])[0])
    np.testing.assert_allclose(a[:, [0, 3, 4]], b[:, [0, 3, 4]], atol=1.e-11)
    np.testing.assert_allclose(a[:, 1] + ids, b[:, 1], atol=1.e-11)


def test_unseen_and_singleton():
    ids = np.arange(64)[None]
    params, dual, result = fit(ids, np.ones((1, 64, 2)))
    assert result['entries'] == 0 and not dual.any()
    assert not predict(ids + 64, params).any()
    steps, _ = encode(ids, np.full((1, 64), .125), params)
    np.testing.assert_array_equal(steps['context'], steps['raw'])
