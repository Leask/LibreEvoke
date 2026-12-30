"""Small context kernel and held-split checks."""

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

import torch

from l156_response import hits
from l187_kernel import center, fit, signals, signed


def test_wedges():
    x = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., 0.]])
    a = torch.arange(4)
    v = signed(x, x, a * 0, a)
    torch.testing.assert_close(v, torch.tensor([1., 0., -1., 0.]))
    torch.testing.assert_close(v, signed(x, x, a, a * 0))


def test_translation_and_single():
    x = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])
    owner = torch.tensor([0, 0, 1])
    w = torch.tensor([.3, .7, 1.])
    v = center(x, owner, w)
    torch.testing.assert_close(v, center(x + 2., owner, w))
    torch.testing.assert_close(v[0], -v[1])
    assert v[-1].norm() == 0.


def test_partial_mapping():
    q = csr_matrix(np.array([[1., 2., 3.]], dtype='f'))
    k = np.zeros((1, 2), dtype=int)
    side = (np.array([0, 1, -1]), np.array([0, 0]), np.eye(2))
    result, meta = signals(q, q, side, side, k, hits(q, q, k), 'cpu')
    assert meta['missing'] == 1
    assert result['learned'][0] == pytest.approx(5., abs=.003)


def test_fold_and_mass():
    base = np.array([.9, 1., 1., 1.1, .7, .8])
    g = np.array([0, 0, 1, 1, 2, 2])
    db = dict(ordinary=np.arange(6).reshape(-1, 2), group=g)
    held = g == 2
    change = np.tile([.3, -.3], 3)
    out, a = fit(base, base, change, db, held)
    with pytest.raises(ValueError, match='Negative mass'):
        fit(base, base, change * -4., db, held)
    change[held] *= -2.
    _, b = fit(base, base, change, db, held)
    assert a == b and 0. < a['coef'] <= 1.
    assert out[:4].sum() == pytest.approx(base[:4].sum())
    with pytest.raises(Exception, match='Training boundary'):
        fit(base, base, change, db, np.arange(6) > 4)
