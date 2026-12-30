"""Check residual energy, degeneracies and original row order."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import l1291_roleview as role


def test_scale_and_offset_are_not_signal():
    rng = np.random.default_rng(48)
    x = rng.normal(size=(5, 64, 7))
    qq = rng.random((5, 64))
    view = np.stack([qq, qq, .5 * qq + 1., 2. * qq + 3.], axis=1)
    residual, energy = role.features(view, x)
    np.testing.assert_allclose(residual, 0., atol=1.e-12)
    np.testing.assert_allclose(energy, 0., atol=1.e-12)


def test_orthogonal_component_and_mask_only():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, 64, 7))
    qq = rng.random((4, 64))
    dd = rng.random((4, 64))
    view = np.stack([qq, dd, qq, dd], axis=1)
    residual, e = role.features(view, x)
    np.testing.assert_allclose(residual[:, :, 0], residual[:, :, 1])
    np.testing.assert_allclose(e[:, 3:], 0., atol=1.e-12)
    for q, r in enumerate(residual[:, :, 0]):
        z = np.column_stack([np.ones(64), x[q], qq[q]])
        v = dd[q] - z @ np.linalg.lstsq(z, dd[q], rcond=None)[0]
        np.testing.assert_allclose(r, v, atol=1.e-12)
        np.testing.assert_allclose(e[q, 1], np.mean(v * v) / np.var(dd[q]))


def test_null_and_invalid():
    x = np.zeros((1, 64, 7))
    view = np.ones((1, 4, 64))
    _, e = role.features(view, x)
    assert role.summary(view, np.zeros((1, 2)), e)['usable'] == 0
    view[0, 3, 17] = np.nan
    with pytest.raises(ValueError, match='Views'):
        role.features(view, x)


def test_order_preserved(monkeypatch):
    def dummy(text, model, tokenizer, keys, original):
        np.testing.assert_array_equal(keys[:, 0], [len(t) for t in text])
        return keys, original

    monkeypatch.setattr(role, 'batch', dummy)
    sizes = np.random.default_rng(17).integers(1, 20, size=23)
    ids = np.stack([sizes, np.arange(23)], axis=1)
    out, w = role.chunk(['a' * n for n in sizes], None, None, ids, ids + 3)
    np.testing.assert_array_equal(out, ids)
    np.testing.assert_array_equal(w, ids + 3)
