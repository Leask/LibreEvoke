"""Tests for continuous sources and cross-group attribution."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1160_concordance import neighbors
from l1161_signedsource import concordance, margins, role


def test_orientation_and_unreachable():
    owner = np.array([0, 0, 0, 0])
    base = np.array([1., 0., 2., 0.])
    after = np.tile(base[:, None], (1, 64))
    after[0, 0] = 0.
    after[2, -1] = 1.
    pairs = np.array([[0, 1], [2, 3]])
    data, info = margins(owner, base, after, pairs, 1)
    flip, _ = margins(owner, base, after, pairs[:, ::-1], 1)
    assert info['far'] == 1
    assert data[1, 0, 0, 0, 0] == 0.
    assert data[1, 0, 0, -1, -1] < 0.
    np.testing.assert_allclose(flip[:, 0], -data[:, 0])
    np.testing.assert_allclose(flip[:, 1], data[:, 1], atol=1.e-12)
    np.testing.assert_allclose(role(data[0], 0).sum(2), 0., atol=1.e-12)


def test_transpose_sources_and_exclusion():
    group = np.array([0, 0, 1, 2])
    ids = np.array([[1, 2], [1, 3], [1, 4], [1, 5]])
    graph = neighbors(ids, group, np.zeros((4, 4)))[0]
    values = np.array([[1., 0.], [1., 0.], [-1., 0.], [1., 0.]])
    data = np.stack([values, -values])
    stats, source, _ = concordance(data, values, group, graph, 4)
    np.testing.assert_allclose(stats['combined'], 0.)
    for i in range(3):
        current = values.copy()
        current[group == i] = 0.
        effect = values.ravel() @ (graph @ current.ravel()) / 4.
        assert np.isclose(effect, stats['signed'][0] - source[i, 0])
    assert not stats['passed']
