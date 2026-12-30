"""Check centering, hit location and FP16 mass."""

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

from l156_response import hits
from l1129_repeats import center
from l1130_corroborate import channels, encode_query, locate


def fixture():
    q = csr_matrix(np.ones((2, 64), dtype='f') * np.array([[1.], [2.]], dtype='f'))
    a = np.zeros((128, 9))
    a[:, 2] = 1.
    z, _ = center(q.data, a, np.tile([0., .5], 64))
    return q, z


def test_scores_match_distinct_slots():
    q, z = fixture()
    d = csr_matrix(np.eye(3, 64))
    keys = np.array([[1, 1], [0, 0], [1, 2]])
    path = locate(q, keys, hits(q, d, keys))
    assert path[1].tolist() == [65, 0, 66]
    x = channels(np.array([2., 1., 2.]), path, z)
    gain = np.full(9, 1.5)
    y, report = encode_query(q, z, gain, np.arange(2))
    assert np.array_equal(x @ np.r_[1., gain], np.array([2.25, .875, 1.75]))
    assert y.data[65] == 2.25 and report['drift'] == 0. and report['changed'] == 2


def test_identity():
    q, z = fixture()
    y, report = encode_query(q, z, np.ones(9), np.array([1]))
    assert np.array_equal(y.data, q.data)
    assert report['moved'] == report['changed'] == 0


def test_round_once():
    q, z = fixture()
    q.data[:] = np.float16(.1)
    y, hp = encode_query(q, z, np.full(9, .7), np.arange(2))
    assert y.data[0] == np.float16(float(q.data[0]) * 1.075)
    assert hp['drift'] < .001
