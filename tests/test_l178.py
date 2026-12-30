"""Accounting for strict judgments checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l178_crossing import account, loss


def test_complete_partition():
    m = np.array([[0., 0.], [-1., 1.], [2., 1.], [2., 3.]])
    z = np.array([[0., 1.], [1., 1.], [0., 1.], [3., 3.]])
    report = account(m, z, np.array([1, 1, 1, 2]))
    assert report['counts'] == [1, 1, 1, 1] and report['sides'] == 3
    assert report['opposed'] == 1
    assert report['pooled']['loss'] == pytest.approx((loss(m) - loss(z)).mean())
    wt = np.array([1., 1., 1., 3.]) / 6.
    assert report['component']['loss'] == pytest.approx(wt @ (loss(m) - loss(z)))


def test_extremes():
    x = np.array([[1000.], [-1000.]])
    np.testing.assert_allclose(loss(x), np.array([0., 1000.]))
    out = account(x, -x, np.zeros(2))
    assert out['pooled']['crossing'] == 0. and out['opposed'] == 0.
