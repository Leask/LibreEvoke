"""Tests for weak ordinal training and grouped direction controls."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy.sparse import csr_matrix
from l1196_colex import activation, design, encode, select


def test_conditioning_reverses_with_shuffled_alignment_but_not_unseen_atom():
    q = csr_matrix(np.ones((2, 64)))
    h = csr_matrix(np.eye(2, 64))
    x = csr_matrix([[1., 0.], [0., 0.]])
    b = csr_matrix(np.eye(2))
    result = activation(q, h, x, b, np.array([0, 1]))
    assert np.array_equal(result[0, :3], [.75, .25, .5])
    assert not result[1].any()
    shuffled = activation(q, h, x, b, np.array([1, 0]))
    assert np.array_equal(shuffled[0, :3], [.25, .75, .5])


def test_excluded_document_cannot_change_features_or_assignment():
    q = csr_matrix(np.ones((2, 64)))
    d = np.eye(3, 64)
    right = np.eye(3)
    ids = np.array([0, 1])
    x = csr_matrix([[1., 0., 0.], [1., 1., 0.]])
    a = design(q, csr_matrix(d), x, csr_matrix(right), ids, 10)
    right[2] = 1.
    d[2] = 1.
    b = design(q, csr_matrix(d), x, csr_matrix(right), ids, 10)
    for k, v in a.items():
        assert np.array_equal(v, b[k])
        assert np.array_equal(np.sort(v), np.sort(a['colex']))


def test_half_storage_preserves_support_and_common_weight():
    q = csr_matrix([[1., 2., 1.]])
    x = encode(q, np.array([[1., .5, 0.]]), -1)
    assert x.data.tolist() == [.875, 2., 1.125]
    assert np.array_equal(q.indices, x.indices)
    assert np.array_equal(q.data, encode(q, np.ones((1, 3)), 1).data)


def test_fit_ignores_held_winners():
    db = dict(group=np.repeat(np.arange(2), 4), links=np.arange(2),
              dual=np.arange(8).reshape(2, 4), ordinary=np.arange(8).reshape(4, 2))
    paired = dict(agree=(db['dual'],))
    train = db['group'] == 0
    pred = np.tile([1., 0.], 4)
    for scale in (-1., 1.):
        pred[~train] *= scale
        choice, stats = select(db, paired, np.zeros(8), dict(minus=-pred, plus=pred), train)
        assert choice == 'plus' and stats['train_w'] == 1
