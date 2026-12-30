"""Bank imprint checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from l136_imprint import budget, derivative, imprint, move, unit, utility


def test_derivatives_are_centered():
    rng = np.random.default_rng(32)
    a, b, h = rng.normal(size=(3, 18, 3))
    t, _ = unit(b)
    g = derivative(a, t)
    fd = (utility(a + 1.e-6 * h, t) - utility(a - 1.e-6 * h, t)) / 2.e-6
    assert np.allclose(fd, (h * g).sum(0))
    assert np.allclose(g.sum(0), 0.) and np.allclose((a * g).sum(0), 0.)


def test_no_birth_or_loss_at_quantization_boundary():
    q = np.array([[0., .125, .25, .75, .9375, 1., 2.], [0.] * 6 + [.25]])
    g = np.broadcast_to(np.arange(7.), q.shape)
    u = move(q, g, g, budget(q))
    assert np.array_equal(u, -move(q, -g, g, budget(q)))
    assert np.array_equal(q > 0., (q + u) > 0.)
    assert (u[0] * g[0]).sum() > 0. and not u[1].any()


def test_validation_probes_cannot_change_fitting():
    rng = np.random.default_rng(136)
    q = sparse.csr_matrix(rng.normal(size=(18, 16)))
    d = sparse.csr_matrix(np.ones((3, 16)) * .25)
    x, y = rng.normal(size=(2, 18, 3))
    use = np.arange(18) < 14

    def fit():
        return imprint(q, d, x, y, use, np.arange(14), np.random.default_rng(1))[0]

    a = fit()
    y[~use] *= -1.
    x[~use] += 1.
    b = fit()
    for k in a:
        assert np.array_equal(a[k], b[k])
