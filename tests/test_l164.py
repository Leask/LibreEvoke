"""Mixed dyad checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l164_dyad import ARMS, align, build, coupled, objective, rotate


def fixture():
    keys = np.array([[i, j] for i in range(2) for j in range(4)])
    db = dict(dual=np.array([[0, 1, 5, 4]]), ordinary=np.array([[1, 2], [5, 6], [3, 2]]),
              ids=keys[:, 1], block=np.zeros(8, int), group=np.zeros(8, int))
    return db, keys, np.arange(4)


def test_matched_agreement_and_guard():
    db, keys, family = fixture()
    selected = align(db, keys, family)
    assert selected['agree'][0].tolist() == [[1, 2, 5, 6]]
    db['ordinary'][1] = [6, 5]
    with pytest.raises(Exception, match='Agreement order'):
        align(db, keys, family)


def test_matches_have_two_families():
    db, keys, family = fixture()
    family[1] = family[2]
    with pytest.raises(Exception, match='Agreement order'):
        align(db, keys, family)


def test_rotation():
    a = np.arange(20).reshape(-1, 4)
    b = rotate(a, np.array([0, 1, 2, 0, 1]))
    np.testing.assert_array_equal(b[:, :2], a[:, :2])
    np.testing.assert_array_equal(b[:, 2:], a[[3, 4, 2, 0, 1], 2:])


def test_slopes_and_symmetry():
    v = np.array([[0., 0.], [10000., -10000.]])
    for separate in [True, False]:
        loss, grad = coupled(v, separate)
        assert np.isfinite(loss).all()
        np.testing.assert_allclose(grad[0], -1. / 3.)
        np.testing.assert_allclose(grad[:, ::-1], coupled(v[:, ::-1], separate)[1])


@pytest.mark.parametrize('arm', ARMS)
def test_gradient_and_isolation(arm):
    from scipy.optimize import check_grad

    db, keys, family = fixture()
    m = align(db, keys, family)
    z = np.random.default_rng(164).normal(size=(8, 4))
    held = np.zeros(len(z), bool)
    x, wt, tasks, _ = build(z, db, m, held)
    args = x, wt, tasks, arm
    err = check_grad(lambda w: objective(w, *args)[0],
                     lambda w: objective(w, *args)[1], np.arange(4.))
    assert err < 1.e-5
    held[4] = True
    with pytest.raises(Exception, match='Paired leak'):
        build(z, db, m, held)
