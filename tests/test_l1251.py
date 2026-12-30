"""Test pair membership, orientation and empty gates."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1251_farvote import partition, screen


def test_breakdown_and_human_inversion():
    ids = np.arange(64)
    w = np.linspace(.15, .20, 64).astype('e').astype(float)
    docs = np.eye(64)[:5]
    docs[-1] *= 10
    grades = np.array([1, 2, 3, 1, 0])
    x, c = partition(ids, w, docs, grades, 0, 0)
    y, _ = partition(ids, w, docs, 3 - grades, 0, 0)
    assert c[1].tolist() == [4, 4, 0]
    assert c[0, 0] == 5
    np.testing.assert_allclose(x[0], x[1] + x[5], atol=1.e-12)
    np.testing.assert_allclose(x[3], x[1] - x[5], atol=1.e-12)
    np.testing.assert_allclose(x[0], -y[0], atol=1.e-12)
    np.testing.assert_allclose(x[7], y[7], atol=1.e-12)


def test_homogeneous_grades():
    x, c = partition(np.arange(64), np.ones(64), np.eye(64)[:4], np.zeros(4), 0, 0)
    assert not x.any() and not c.any()


def test_both_metrics_and_all_controls():
    diff = np.ones((12, 3, 2))
    assert screen(diff)['passed']
    assert not screen(diff[:0])['passed']
    diff[:, 1, 1] = 0
    assert not screen(diff)['passed']
