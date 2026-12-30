"""Full peak context checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix

from l167_basis import transfer, validate


def test_missing_and_shared():
    old = csr_matrix([[0., 2., 1.], [3., 0., 2.]])
    new = csr_matrix([[0., 3., 2.], [0., 5., 4.]])
    states = np.eye(4)
    ix, owner, data = transfer(old, new, np.array([0, 0, 2, 3]), states)
    assert ix.tolist() == [0, 0, -1, 1]
    assert owner.tolist() == [0, 1]
    np.testing.assert_array_equal(data, states[[0, 3]])
    got = validate(old, ix, owner, data)
    assert got['mass'] == pytest.approx(5. / 8.)
    assert got['support'] == .75
    with pytest.raises(ValueError, match='Wrong owner'):
        validate(old, ix, owner[::-1], data)


def test_shared_token_cannot_cross_documents():
    x = csr_matrix(np.eye(2))
    with pytest.raises(ValueError, match='Crossed token'):
        transfer(x, x, np.array([0, 0]), np.eye(2))


def test_missing_id_cannot_borrow_another_documents_match():
    x = csr_matrix(np.eye(2))
    y = csr_matrix([[0., 1.], [1., 1.]])
    ix, owner, data = transfer(x, y, np.arange(3), np.eye(3))
    assert ix.tolist() == [-1, 0]
    assert validate(x, ix, owner, data)['missing'] == 1
