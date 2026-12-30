"""Check single-query isolation and weighted covariance."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1226_queryfield import archive, average, encode, fit_field, representation, supervised, train


def sample():
    rng = np.random.default_rng(1226)
    ids = np.stack([rng.permutation(160)[:64] for _ in range(12)])
    w = rng.uniform(.01, .2, ids.shape).astype('e').astype(float)
    m = rng.normal(size=(4, 13, 2, 2, 2))
    return ids, w, m


def test_side_exposure_and_mass_are_not_pair_duplication():
    m = np.ones((2, 13, 2, 2, 2))
    m[0, :, :, 0, 0] = -1
    m[1, :, :, 1, :] = -1
    v = supervised(m)[0]
    _, mass = average(v)
    assert np.array_equal(mass, [.5, 0., .25, .25])
    assert np.array_equal(supervised(-m)[0], -v)


def test_matches_literal_covariance():
    ids, w, m = sample()
    y, mass = average(supervised(m)[0])
    x = representation(ids[:8], w[:8], 'shape')
    b, shift, mean = fit_field(x, y, mass)
    a = x.toarray()
    centered = a - mass @ a
    assert np.allclose(b, (centered.T * mass) @ (y - mean))
    assert np.allclose(x @ b + shift, centered @ b)


def test_destination_independent():
    ids, w, m = sample()
    model = train(ids[:8], w[:8], m)
    one = encode(model, ids[:8], ids[9:10], w[9:10])[0]
    batch = encode(model, ids[:8], ids[8:], w[8:])[0]
    for k in one:
        assert np.array_equal(one[k][0], batch[k][1])


def test_local_receipt_names():
    root = Path(__file__).resolve().parent
    path = root / 'l1226_run.py'
    if not path.exists():
        path = root.parent / 'scripts' / path.name
    assert repr(Path(__file__).name) in path.read_text(encoding='utf-8')


def test_archive_cannot_overwrite_trained_offset():
    a = dict(margin_offset=np.ones(3))
    b = dict(margin_offset=np.ones(64))
    result = archive(a, b, {})
    assert result['fit_margin_offset'] is a['margin_offset']
    assert result['margin_offset'] is b['margin_offset']
    with pytest.raises(ValueError, match='Duplicate archive key'):
        archive(a, b, b)
