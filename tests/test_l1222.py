"""Within-frequency columns and wins are separate interventions."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1222_withinrate import summary, variants


def test_frequency_blocks_are_exact():
    ids = np.array([[4, 1, 3, 2, 0]])
    phi = np.zeros((1, 5, 3))
    phi[0, :, 1] = [1, 2, 1, 2, 0]
    phi[0, :, 2] = [1, 4, 3, 2, 7]
    v = variants(ids, phi)
    assert v['mean'].tolist() == [[2., 3., 2., 3., 7.]]
    assert v['reverse'].tolist() == [[3., 2., 1., 4., 7.]]
    assert not v['drop'].any()


def test_ties_follow_atoms_not_storage_order():
    ids = np.array([[1, 3, 0, 2]])
    phi = np.zeros((1, 4, 3))
    phi[0, :, 2] = [2, 3, 2, 1]
    order = [2, 1, 3, 0]
    a = variants(ids, phi)
    b = variants(ids[:, order], phi[:, order])
    assert np.array_equal(a['reverse'][:, order], b['reverse'])


def test_private_sign_not_automatically_a_win():
    a = np.array([1, 1, -1, -1, 1, 0, -1, 1])
    b = np.array([1, 0, -1, 1, 1, 1, 0, 1])
    assert summary(a, b) == dict(margins=4, signs=4, repaired=1, lost=1, changes=3)
