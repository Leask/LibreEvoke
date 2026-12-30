"""Do not count directions, ties or label reflections as new queries."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1223_flipbudget import contrast, describe, directions, stable, votes


def test_antipodes_are_balanced():
    u = directions()
    assert u.shape == (13, 3)
    assert len(np.unique(np.vstack([u, -u]), axis=0)) == 26
    assert np.allclose(u.T @ u, np.eye(3) * 13 / 3)


def test_tied_order_and_strict_wins():
    m = np.array([[[[[2., 1.], [-1., -1.]], [[1., 1.], [0., 1.]]]]])
    scores = votes(m)
    assert contrast(scores['win']).tolist() == [[[1, 1]]]
    assert contrast(scores['net']).tolist() == [[[2, 1]]]
    assert stable(contrast(scores['net'])).tolist() == [[1]]
    assert np.array_equal(votes(-m)['net'], -scores['net'])
    m[0, 0, 1, 0] = [-1., -1.]
    assert not stable(contrast(votes(m)['win'])).any()


def test_episodes_are_units():
    values = np.zeros((32, 13, 2, 2), dtype=int)
    values[:, 0, :, 0] = 1
    assert describe(values, {})['sufficient']
    values[0, :, :, 0] = 1
    d = describe(values, dict(flat=np.zeros((32, 13))))
    assert d['total'] == 44 and d['exposed'] == 32 and not d['sufficient']
    assert d['agreement']['flat']['tied'] == 44
    values[:, :, 1, 0] = 0
    assert describe(values, {})['unstable'] == 44
    assert describe(values, {})['exposed'] == 0
