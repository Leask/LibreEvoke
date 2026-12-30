"""Angular feature invariants and a scalar ranking reference."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1275_rankbands import SIZES, angular, permutation, predict


def sample():
    rng = np.random.default_rng(1275)
    ids = np.stack([rng.permutation(80)[:64] for _ in range(3)])
    w = rng.uniform(.01, 1., ids.shape)
    bank = rng.normal(size=(80, 16))
    bank /= np.linalg.norm(bank, axis=1)[:, None]
    return ids, w, bank


def test_scalar_reference():
    ids, w, bank = sample()
    x = angular(ids, w, bank[ids])[0]
    for q, (key, weights) in enumerate(zip(ids, w, strict=True)):
        expected = []
        for i, atom in enumerate(key):
            pairs = sorted([(-bank[atom] @ bank[k], k, weights[j])
                            for j, k in enumerate(key) if j != i])
            z = [-c * mass / (weights.sum() - weights[i]) for c, _, mass in pairs]
            expected.append([sum(z[k - 1:2 * k - 1]) / np.sqrt(k) for k in SIZES])
        expected = np.array(expected)
        np.testing.assert_allclose(x[q], expected - expected.mean(0), atol=1.e-13)


def test_scramble_and_total():
    ids, w, bank = sample()
    bands, scrambled, total, _ = angular(ids, w, bank[ids])
    assert not np.allclose(bands, scrambled)
    assert not np.array_equal(permutation(ids[0]), permutation(ids[1]))
    for f in bands, scrambled:
        np.testing.assert_allclose(f @ np.sqrt(SIZES), total[:, :, 0], atol=1.e-13)


def test_change_of_basis():
    ids, w, bank = sample()
    orth, _ = np.linalg.qr(np.random.default_rng(27).normal(size=(16, 16)))
    actual = angular(ids, w, (bank @ orth)[ids])
    for x, y in zip(actual, angular(ids, w, bank[ids]), strict=True):
        np.testing.assert_allclose(x, y, atol=1.e-13)


def test_tie_break_and_reorder():
    ids, w, bank = sample()
    bank[:] = bank[0]
    x = angular(ids, w, bank[ids])
    alt = ids[:, ::-1]
    y = angular(alt, w[:, ::-1], bank[alt])
    for a, b in zip(x, y, strict=True):
        np.testing.assert_allclose(a, b[:, ::-1], atol=1.e-13)


def test_unit_weight_limit():
    ids, w, bank = sample()
    x, _, _, y = angular(ids, np.ones_like(w), bank[ids])
    np.testing.assert_allclose(x, y, atol=1.e-13)


def test_independent_predictions():
    ids, w, bank = sample()
    params = np.random.default_rng(19).normal(size=(16, 5))
    out = predict(ids, w, bank, params)
    for i in range(len(ids)):
        part = slice(i, i + 1)
        np.testing.assert_array_equal(out[part], predict(ids[part], w[part], bank, params))
