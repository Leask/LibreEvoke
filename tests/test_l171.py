"""Posting gate checks."""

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
from l164_dyad import coupled
from l171_refit import ARMS, compile_scores, fit, loss, training


def example():
    x = csr_matrix(np.tile([1., 2., 3., 4., 5., 6.], (6, 1)).astype('f'))
    q = csr_matrix(np.tile([2., 0., 1., 3., 1., 1.], (6, 1)).astype('f'))
    ids = np.arange(6)
    keys = np.c_[ids, ids]
    pos = np.arange(x.nnz)
    pos[5::6] = -1
    band = np.tile([0, 0, 1, 1, 1, 1], 6)
    c = np.ones(9)
    c[1] = .5
    return compile_scores(x, pos, keys, hits(q, x, keys), band, c)


def test_compiled():
    base, delta = example()
    t = np.arange(delta.shape[1]) % 6
    np.testing.assert_allclose(base, 2. + .5 * (3. + 12. + 5. + 6.))
    np.testing.assert_allclose(delta @ t, -.5 * 2. / 3.)
    np.testing.assert_allclose(delta @ np.ones_like(t), 0., atol=1.e-12)


@pytest.mark.parametrize('arm', ARMS)
def test_disjoint(arm):
    base, delta = example()
    base += np.arange(len(base))
    g = np.arange(6)
    db = dict(ordinary=g.reshape(3, 2), group=g // 2)
    paired = dict(agree=(g[:4].reshape(1, 4), g[:1]), reverse=(g[:4].reshape(1, 4), g[:1]))
    held = g >= 4
    rng = np.random.default_rng(171)
    h = torch.tensor(rng.normal(size=(delta.shape[1], 8)), dtype=torch.float32)
    perm = torch.arange(len(h) - 1, -1, -1)
    a = training(db, held, paired, base, delta, 'cpu')
    base[held] *= -100.
    b = training(db, held, paired, base, delta, 'cpu')
    x, _ = fit(h, perm, a, arm, steps=3)
    y, _ = fit(h, perm, b, arm, steps=3)
    np.testing.assert_array_equal(x, y)
    assert abs(x).max() > 0.


@pytest.mark.parametrize('independent', [False, True])
def test_paired_loss(independent):
    z = torch.tensor([1., 2., 3., 1.], requires_grad=True)
    task = torch.arange(4).view(1, 4), torch.ones(1)
    tasks = dict(ordinary=(torch.arange(2).view(1, 2), torch.ones(1)), agree=task, reverse=task)
    val = loss(z, tasks, 'independent' if independent else 'joint')
    ref, _ = coupled(np.array([[-1., 2.]]), independent)
    assert val.item() == pytest.approx(.5 * (np.logaddexp(0., 1.) + ref[0]))
