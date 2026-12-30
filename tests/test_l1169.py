"""Tests for protected posting reach."""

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

from l127_router import match
from l1169_slotbounds import inward, study, targets


@pytest.mark.parametrize('sign', [-1, 1])
def test_inward_is_farthest_representable(sign):
    old = np.array([1., 2., 1., 1., 2. ** -24, 65504.])
    limit = np.array([0., .0011, .13, .25, .2, np.inf])
    step = inward(old, limit, sign)
    assert np.all(step <= limit)
    value = (old + sign * step).astype('e')
    with np.errstate(over='ignore'):
        other = np.nextafter(value, np.float16(sign * np.inf))
    assert ((abs(other.astype(float) - old) > np.minimum(.25 * old, limit)) | (other == 0.)).all()


@pytest.mark.parametrize('protect', [True, False])
def test_separate_hits_outperform_shift_unless_ordinary_blocks(protect):
    q = csr_matrix([[1., 0.], [0., 1.], [1., 0.]])
    d = csr_matrix([[1., 1.], [1.125, 1.0625]])
    keys = np.array([[0, 0], [0, 1], [1, 1], [1, 0], [2, 1], [2, 0]])
    lex = np.zeros(len(keys))
    lex[5] = .0625
    tasks = dict(dual=np.array([[0, 1, 2, 3]]), agree=np.empty((0, 4), int),
                 ordinary=np.array([[4, 5]])[:int(protect)])
    r, _ = study(q, d, keys, lex + match(q, d, keys), lex, tasks,
                 np.zeros(len(keys), bool), np.zeros(len(keys), int))
    assert r['common'] == r['isolated'] == 0
    for result in r['results'].values():
        assert result['budget'] == 1
        assert result['stored'] == result['beyond'] == result['either'] == int(not protect)


def test_target_is_the_only_nonwinning_side():
    rows = np.arange(16).reshape(4, 4)
    scores = np.array([0, 1, 0, 1, 2, 1, 0, 0, 0, 3, 1, 0, 1, 0, 2, 0])
    got = targets(rows, scores)
    assert [x.tolist() for x in got] == [[0, 1, 1, 2], [1, 2], [6, 8], [7, 9], [0, 3]]
