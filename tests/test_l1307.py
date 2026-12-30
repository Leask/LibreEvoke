"""Check query graph invariants and signed out-of-market predictions."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1307_neighborvote import features, learn, messages, policy, predict, reduction


def fixture():
    rng = np.random.default_rng(33)
    ids = np.stack([rng.permutation(80)[:64] for _ in range(5)])
    w = rng.uniform(1., 2., ids.shape).astype('e')
    bank = rng.normal(size=(80, 16))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    return dict(qi=ids, qw=w), bank


def test_permutation_and_isolation():
    rows, bank = fixture()
    full = features(rows, bank)
    reverse = features({k: v[:2, ::-1] for k, v in rows.items()}, bank)
    for x, y in zip(full, reverse, strict=True):
        np.testing.assert_allclose(x[:2, ::-1], y, atol=1.e-10)
    for z in full[1:]:
        np.testing.assert_allclose(full[0].transpose(0, 2, 1) @ z, 0., atol=1.e-10)


def test_degenerate_graph():
    rows, _ = fixture()
    ids = rows['qi']
    z = messages(ids, np.ones((len(ids), 64, 3)), np.ones((len(ids), 64, 7)))
    assert not z.any()


def test_recover_only_new_axis():
    rows, bank = fixture()
    f = features(rows, bank)
    y = f[1][..., 2]
    axis = np.stack([y, y, y * 0., y * 0.], axis=1)
    axes = np.stack([axis, axis], axis=1)
    counts = np.ones((5, 2))
    coef = learn(f, axes, counts)
    np.testing.assert_allclose(coef[:, :2], 0., atol=1.e-10)
    parts = predict(f, coef)
    real, fake = reduction(parts, axes, counts)
    assert real > .99 and real > fake
    step = policy(rows, parts)
    np.testing.assert_equal(step[:, 0], -step[:, 5])


def test_inactive_half_does_not_matter():
    rows, bank = fixture()
    f = features(rows, bank)
    axes = np.zeros((5, 2, 4, 64))
    counts = np.tile([0, 1], (5, 1))
    axes[:, 0] = 100.
    assert not learn(f, axes, counts).any()
