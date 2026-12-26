"""L1.4 invariants for candidate identity and unobserved labels."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l13_scores import D, SIZE
from l14_data import LIMIT, bounds
from l14_features import atoms, augment, lexical, words
from l14_rank import ARMS, conflicts, direction, view
from l14_transfer import decompose, judgment_bounds


def test_partition_slices_contiguous():
    indices = [i for k in LIMIT for i in bounds(k)]
    assert indices == list(range(sum(LIMIT.values())))


def test_lexical_order_and_number_conflict():
    q = 'red lamp 12W'
    idf = dict.fromkeys(words(q), 1.)
    matched, exact = lexical(q, 'red lamp 12w', idf)
    wrong, different = lexical(q, 'lamp red 15W', idf)
    assert matched[0] == matched[6] == 1.
    assert wrong[0] < 1 and wrong[6] == 0.
    assert exact[3] == exact[8] == 0.
    assert different[3] == different[8] == 1.


def test_equal_dot_different_evidence():
    q = np.array([1., 1.])
    hits = np.array([[1., 1.], [2., 0.], [0., 0.]])
    x = atoms(q, hits)
    assert (hits @ q)[0] == (hits @ q)[1]
    assert x[0, 1] > x[1, 1]
    assert x[0, 4] < x[1, 4]
    assert np.isfinite(x).all()
    assert np.allclose(atoms(q[::-1], hits[:, ::-1]), x)


def test_padding_does_not_affect_normalization():
    x = augment([[1, 0], [0, 0]])
    assert x.shape == (SIZE, 4)
    assert (x[2:] == 0).all()
    assert np.isfinite(x).all()


def test_equal_width_and_no_grade_leakage():
    ds = {k: np.ones((2, SIZE, 1), 'f') for k in ('x', 't', 'xtra', 'a')}
    expected = {'S': 1, 'T': 2, 'X': 3, 'A': 2, 'XA': 4}
    for arm in ARMS:
        x = view(ds, arm)
        assert x.shape == (2, SIZE, 4)
        assert np.all(x.sum(2) == expected[arm])
        assert np.array_equal(x, view(dict(ds, gains=np.ones(2)), arm))


def test_conflict_selection_without_grades():
    ds = {'ids': np.tile(np.arange(SIZE), (3, 1)), 'x': np.zeros((3, SIZE, 2))}
    ds['x'][:2, 0] = [1., -1.]
    i, j, valid = conflicts(ds)
    assert valid.tolist() == [True, True, False]
    assert i[0] == 0 and D[j[0]] == 0
    y = np.zeros((3, SIZE))
    y[0, 0] = y[1, j[1]] = 1.
    ds['gains'] = y
    assert direction(ds, y, (i, j, valid)) == 1.
    assert direction(ds, -y, (i, j, valid)) == 0.
    assert direction(ds, y * 0., (i, j, valid)) == .5


def test_judged_order_and_slot_accounting():
    y = np.zeros(SIZE)
    y[:2] = [3., 1.]
    mask = np.arange(SIZE) < 2
    idx = np.arange(SIZE)
    reverse = idx.copy()
    reverse[:2] = [1, 0]
    shift = np.roll(idx, 10)
    assert decompose(y, mask, reverse)[1] == 0.
    assert decompose(y, mask, shift)[0] == 0.
    for r in (idx, shift, reverse, np.roll(reverse, 10)):
        parts = decompose(y, mask, r)
        assert sum(parts[:2]) == pytest.approx((y[r] - y) @ D)
    assert decompose(y, ~np.zeros(SIZE, bool), shift)[1] == 0.
    assert decompose(0. * y, np.zeros(SIZE, bool), shift) == (0., 0., 0., 0.)


def test_bounds_against_brute_force():
    y = np.zeros(SIZE)
    y[:3] = [3., 1., 0.]
    mask = np.ones(SIZE, bool)
    mask[2:4] = False
    delta = D[np.roll(np.arange(SIZE), 2)] - D
    options = []
    for a in (0, 1, 3):
        for b in (0, 1, 3):
            target = y.copy()
            target[~mask] = [a, b]
            options.append((target @ delta) / (np.sort(target)[::-1] @ D))
    got = judgment_bounds(y, mask, y[:10], delta)
    assert got == pytest.approx([min(options), max(options)])
    got = judgment_bounds(y, np.ones(SIZE, bool), y[:10], delta)
    assert got == pytest.approx([options[0], options[0]])
