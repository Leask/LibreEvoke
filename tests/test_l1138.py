"""Check guarded optimization and measured score movement."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l166_neighbors import train
from l1138_guarded import fit, loss, motion, protect, references


def fixture():
    rng = np.random.default_rng(113801)
    z = rng.normal(size=(512, 10))
    ix = np.arange(512).reshape(-1, 2)
    redo = (z[ix[:, 0], 0] < z[ix[:, 1], 0]) & (rng.random(len(ix)) < .66)
    ix[redo] = ix[redo, ::-1]
    task = dict(ordinary=ix, group=np.arange(len(z)) // 8)
    return z, task, np.arange(len(z)) >= 480


def test_exact_gradient():
    rng = np.random.default_rng(5)
    w, x = rng.normal(size=10), rng.normal(size=(30, 10))
    u, d = np.ones(30) / 30, rng.normal(size=10)
    _, grad = loss(w, x, u)
    delta = loss(w + 1.e-6 * d, x, u)[0] - loss(w - 1.e-6 * d, x, u)[0]
    assert delta / 2.e-6 == pytest.approx(grad @ d, abs=1.e-6)


def test_guard_does_not_use_held_features():
    z, task, held = fixture()
    base = np.ones(9)
    eq, _ = protect(z, task, held, base)
    z[held] = np.nan
    other, _ = protect(z, task, held, base)
    assert np.array_equal(eq, other)
    assert np.linalg.matrix_rank(eq) == 2


def test_feasible_motion_and_projection():
    z, task, held = fixture()
    base = np.linspace(.5, 1.5, 9)
    eq, metric = protect(z, task, held, base)
    _, saved = train(z, task, {}, held, False)
    c, hp = fit(z, task, held, eq, base, saved)
    assert hp['final'] <= hp['prior']
    assert np.max(abs(c - base)) > 1.e-4
    d = z[:, 1:] @ (c - base)
    delta = motion(metric, c - base, d, d + z.sum(1))
    assert delta['rounding']['rms'] < 1.e-10
    assert delta['actual']['leak'] > .1
    assert delta['raw']['leak'] < 1.e-8
    with pytest.raises(ValueError):
        fit(z, task, held, eq, base, [0., 0.])


def test_zero_step_and_controls():
    z, task, held = fixture()
    _, metric = protect(z, task, held, np.ones(9))
    zero = np.zeros(len(z))
    result = motion(metric, np.zeros(9), zero, zero)
    assert result['actual']['share'] == 0.
    for key in 'ab':
        checks = references(key)
        assert len(set(checks)) == 11
        assert 'guard_source_' + key not in checks
        assert 'guard_even_' + key in checks
