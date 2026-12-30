"""Posting role checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l149_role import design, predict, roles, train


def test_first_role_and_field_priority():
    x = roles('Case A1 case for Blue Phone', ['case', 'blue', 'case phone', None])
    assert x['case'] == (0, 4, 6)
    assert x['phone'] == (2, 5, 8)
    assert x['a1'] == (0, 3, 9)
    assert x['blue'] == (2, 5, 7)


def test_document_round_trip():
    row = np.array([0, 0, 1])
    role = np.array([[0, 3, 7], [0, 4, 9], [2, 5, 8]])
    mass = np.array([1., 2., .5])
    coef = np.linspace(.25, 4., 10)
    x = design(3, row, mass, role)
    np.testing.assert_allclose(x.sum(1), [3., .5, 0.])
    np.testing.assert_allclose(x @ coef, predict(3, row, mass, np.ones(3), role, coef))


def test_held_labels_do_not_train():
    db = dict(ordinary=np.array([[0, 1], [2, 3]]), group=np.array([1, 1, 2, 2]))
    sem = np.zeros(4)
    x = np.eye(4, 10) * .01
    keep = db['group'] == 1
    first, _ = train(sem, x, db, keep, 'learned')
    assert first[0] > 1. > first[1]
    db['ordinary'][1] = [3, 2]
    second, _ = train(sem, x, db, keep, 'learned')
    np.testing.assert_array_equal(first, second)
