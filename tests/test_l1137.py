"""Check training subspaces and query-level alignment."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1137_contrast import analyze, basis, group, offdiag, summarize


def test_pair_cluster():
    x = np.arange(16.)[:, None] ** 2
    edges = np.array([[0, 1], [2, 3], [9, 8], [11, 10]])
    assert np.array_equal(group(x, edges, 2).ravel(), [-3., 19.])
    with pytest.raises(ValueError):
        group(x, edges[[0, 2, 1, 3]], 2)


def test_offdiag_matches_ordered_exclusion():
    x = np.array([[1., -1.], [2., 3.], [-1., -1.]])
    dots = [a @ b for i, a in enumerate(x) for j, b in enumerate(x) if i != j]
    assert offdiag(x) == pytest.approx(np.mean(dots))
    assert offdiag(np.eye(10)) == pytest.approx(0.)
    with pytest.raises(ValueError):
        offdiag(x[:1])


def test_worst_question_and_null():
    rng = np.random.default_rng(75)
    a, b = rng.normal(size=(2, 8, 3))
    signs = rng.choice([-1., 1.], size=(2, 31, 8))
    row = summarize(a, b, 1.e6, signs)
    worst = min(np.delete(x, i, axis=0).mean(0) @ y.mean(0)
                for x, y in ((a, b), (b, a)) for i in range(8))
    assert row['worst'] == pytest.approx(worst)
    assert not row['passed']
    assert not summarize(a, -a, 0., signs)['passed']


def test_no_nuisance_leakage():
    rng = np.random.default_rng(308)
    x = rng.normal(size=(40, 10))
    w = np.arange(1., 41.)
    z, gram, _ = basis(x, w / w.sum())
    assert np.allclose(z.T @ gram @ z, np.eye(10))
    assert np.allclose(np.ones(10) @ gram @ z[:, 1:], 0.)
    assert np.allclose(np.r_[0., np.ones(9)] @ gram @ z[:, 2:], 0.)
    x[:, -1] = x[:, 2]
    with pytest.raises(ValueError):
        basis(x, w / w.sum())


def test_cell_permutation_invariance():
    rng = np.random.default_rng(34)
    x = rng.normal(size=(30, 10))
    mass = np.ones(30) / 30
    names = ['source_a', 'source_b', 'null_a', 'null_b']
    banks = {name: rng.normal(size=(6, 10)) for name in names}
    perm = np.r_[0, rng.permutation(9) + 1]
    full = analyze(x, mass, banks)
    shuffled = analyze(x[:, perm], mass, {k: v[:, perm] for k, v in banks.items()})
    assert full['full'] == pytest.approx(shuffled['full'])
    for name, row in full['parts'].items():
        assert row == pytest.approx(shuffled['parts'][name])
