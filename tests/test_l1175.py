"""Tests for scope and document concentration."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1175_linkcredit import concentration, deletion, interaction


def test_hierarchical_deletion_reweights_links_not_rows():
    groups = np.array([0, 0, 1, 2, 3])
    g = deletion(np.array([1., 1., 0., -1., 1.]), groups, np.array([0, 0, 1, 2]))
    assert g['worst'] == 0 and not g['passed']
    assert g['linked'] == pytest.approx(1. / 6.)
    assert g['weakest'] == -.25
    assert g['biggest_loss'] == -1.


def test_incident_deletion_counts_every_row_only_once_per_document():
    data = concentration(np.array([[0, 1], [0, 2], [1, 4], [2, 3]]), np.array([1, 2, -1, 1]))
    assert data == dict(active=4, top=3, worst=0)


def test_new_win_vs_saved_win():
    old = np.array([[0., 1., 4., 2.], [2., 1., 4., 2.]])
    new = np.array([[.75, .5, 4., 2.], [4., 3., 4., 2.]])
    v = interaction(old, new, np.array([[1, 2, 2, 1], [3, 4, 4, 3]]), np.array([0, 1]))
    assert v['parts'] == [0, 1, 0, 1]
    assert v['preserved'] == v['synergy'] == 1
