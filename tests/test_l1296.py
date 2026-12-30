"""Check strict endpoints, ties and protection without product data."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1296_atomscale import (
    ARMS, FIELDS, centered, contrasts, fit, lex, pairing, passed, reference, score,
)


def sample():
    return dict(qi=np.array([[1, 2], [2, 3]]), qw=np.array([[1., 1.], [2., 1.]]),
                di=np.array([[1, 2, -1], [1, 3, 2], [2, 3, 4], [3, 4, 1], [4, 2, -1]]),
                dw=np.array([[1., 2., 0.], [1., 1., 1.], [1., 2., 2.], [1., 2., 2.], [1., 1., 0.]]),
                length=np.array([2, 3]), grade=np.array([0, 1, 0, 1, 2]))


def test_centering_with_padding_and_unseen_atom():
    rows = sample()
    bank = reference(rows)
    assert bank[10, 0] == bank[10, 1]
    np.testing.assert_allclose(bank[1, 0], (4. + 8. * bank[1, 1]) / 11.)
    for delta in list(centered(rows['dw'], rows['di'], bank))[:4]:
        np.testing.assert_allclose(delta.sum(1), 0., atol=1.e-12)
        assert not delta[rows['di'] < 0].any()


def test_expected_pairing_and_mass_error():
    rows = sample()
    result, err = score(rows, reference(rows), np.zeros(5))
    assert err == 0.
    np.testing.assert_equal(result, np.repeat(np.array([[3], [2], [4], [1], [2]]), 7, axis=1))
    np.testing.assert_equal(pairing(rows, True)[1], [0, 1, 2, 3, 4, 5, 0, 1, 6, 7, 8, 9])


def test_conditions_and_equal_query_weight():
    rows = sample()
    z = lex(np.array([[1., 2.]]), np.array([[2., 3.], [5., 8.]]))
    np.testing.assert_equal(z, [[2., 5., 6., 16.]])
    s = score(rows, reference(rows))[0]
    _, base, weight = contrasts(rows, s, np.zeros((5, 4)))
    np.testing.assert_allclose(weight, [.5, 1 / 6., 1 / 6., 1 / 6.])
    np.testing.assert_equal(base[:, 0], [-1., -3., -2., 1.])


def test_boundaries_and_veto():
    dx = np.array([[1., -1., 0.]])
    opt, _ = fit(dx, np.ones((1, 4)), np.ones(1))
    np.testing.assert_allclose(opt[:, 0], [.5, -.5, 0.], atol=1.e-11)
    assert (opt[:2, 2] > 0.).all()
    r = {a: dict.fromkeys(FIELDS, float(a == 'relative')) for a in ARMS}
    assert passed(r)
    r['base']['private'] = 2.
    assert not passed(r)
