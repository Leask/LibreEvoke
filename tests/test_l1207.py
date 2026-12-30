"""Source-label isolation, exact symmetry and movement checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1207_pairedstep import evaluate, transport


def test_symmetric_storage_at_binade_boundaries():
    w = np.array([1., 1.9990234375, .45, 3., .001, 2.], dtype='e').astype(float)
    h = np.arange(len(w))
    x = transport(w, h, h)
    assert x.sum() == 0. and x @ h > 0.
    assert (abs(x) <= .25 * w).all()
    for v in (w - x, w + x):
        assert np.array_equal(v, v.astype('e'))
    assert not transport(w, h * 0., h).any()


def test_permutation_and_tied_derivatives():
    ids = np.array([3, 1, 4, 7, 8])
    w = np.ones(len(ids))
    h = np.array([2., 1., 1., 1., 0.])
    first = transport(w, h, ids)
    assert np.array_equal(first, transport(w, h[::-1], ids[::-1])[::-1])
    assert np.array_equal(first, [.25, 0., 0., 0., -.25])


def test_opposite_label_cannot_change_source_action():
    data = dict(qi=np.tile(np.arange(64), (2, 1)), qw=np.ones((2, 64)),
                di=np.array([[3], [8], [3], [8]]), dw=np.ones((4, 1)),
                orientation=np.array([[1, 1]]))
    info, saved = evaluate(data)
    assert info['means']['other']['human'] == [1., 1.]
    data['orientation'][0, 1] = -1
    other, new = evaluate(data)
    assert other['means']['other']['human'] == [0., -1.]
    assert np.array_equal(saved['source0_human'], new['source0_human'])
    data['di'][2:] = [[5], [11]]
    _, third = evaluate(data)
    assert np.array_equal(saved['step0'], third['step0'])
    assert np.array_equal(new['source0_native'], third['source0_native'])
