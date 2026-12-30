"""Projected gradient checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import torch

from l176_geometry import derivatives, project, risks, summary, tasks


@pytest.mark.parametrize('normals', [
    [[1., 0., 0.], [0., 1., 0.]],
    [[1., 0., 0.], [1., 0., 0.]],
    [[1., 0., 0.], [-1., 0., 0.]],
    [[1., 2., 0.], [-1., -1., 0.]],
])
def test_cone(normals):
    n = np.asarray(normals)
    u = np.array([-1., -.5, .7])
    got = project(u, n)
    assert (n @ got >= -1.e-9).all()
    assert abs(got @ (u - got)) < 1.e-9
    sample = np.random.default_rng(176).normal(size=(1000, 3))
    feasible = sample[(sample @ n.T >= 0).all(1)]
    assert np.all(np.linalg.norm(feasible - u, axis=1) >= np.linalg.norm(got - u) - 1.e-10)


def test_matched_transfer():
    db = dict(ordinary=np.arange(4).reshape(2, 2), dual=np.arange(4).reshape(1, 4), group=np.zeros(4))
    paired = dict(agree=(np.array([[1, 0, 3, 2]]), np.array([0])))
    data = tasks(db, paired, np.ones(4, bool), 'cpu')
    x = torch.tensor([1., 2., -1., 4.], dtype=torch.double)
    grads, _, error = derivatives(lambda w: risks(w, data), x)
    r = summary(grads, grads)
    np.testing.assert_allclose(np.diag(r['transfer']), np.ones(4))
    assert min(r['constrained'][1:3]) > -1.e-9
    assert error < 1.e-7


def test_held_evaluation_does_not_steer_projection():
    a, b = np.random.default_rng(176).normal(size=(2, 4, 6))
    x = summary(a, b)
    y = summary(a, -b)
    assert x['constrained'] == y['constrained'] and x['retained'] == y['retained']
    np.testing.assert_allclose(x['protected'], -np.asarray(y['protected']))
