"""Verify intercept reflection, prediction boundaries and grid matching."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1205_pairedcurve import objective, train
from l1216_companions import experiment
from l1217_oddpair import OLD, compare, gate, reflected


def test_odd_gradient_identity():
    x = np.random.default_rng(51).normal(size=(13, 2, 4))
    y = np.arange(len(x)) % 2

    def grad(m, t):
        return objective(m, t, np.zeros(3))[1]

    diff = grad(x, y) - grad(x, np.full(len(y), .5))
    assert np.allclose(grad(reflected(x), np.tile(y, 2)), diff, atol=1.e-13)


def test_orientation_and_offset_symmetry():
    x = np.random.default_rng(18).normal(size=(24, 2, 4))
    y = np.ones(len(x) * 2)
    a = train(reflected(x), y)[0]
    assert np.linalg.norm(a) > 0.
    assert np.allclose(a, -train(reflected(x), 1. - y)[0])
    x[:, :, 0] *= -1.
    assert np.allclose(a, train(reflected(x), y)[0])
    assert np.allclose(0., train(reflected(x), .5 * y)[0])


def test_gate_is_joint_and_strict():
    scores = dict(full=dict(wins=2, net=1, private=3), base=dict(wins=1, net=1, private=4))
    assert gate(scores) == dict(base=False, retention=False)
    scores['full'].update(net=2, private=4)
    assert all(gate(scores).values())


def test_target_values_cannot_enter_actions():
    rng = np.random.default_rng(362)

    def fixture():
        return dict(qi=np.stack([rng.permutation(96)[:64] for _ in range(8)]),
                    qw=rng.uniform(.1, 2., (8, 64)).astype('e').astype('f'),
                    di=np.tile(np.arange(96), (40, 1)),
                    dw=rng.uniform(.1, 2., (40, 96)).astype('e').astype('f'),
                    labels=np.ones((8, 2)), target=np.ones(4))

    a, b = fixture(), fixture()
    _, first = compare(a, b)
    _, prior = experiment(a, b)
    for new, old in OLD.items():
        for key in ('step_', 'design_', 'margin_'):
            assert np.array_equal(first[key + new], prior[key + old])
    b['dw'] *= .5
    b['target'] *= -1
    b['labels'] *= -1
    _, second = compare(a, b)
    for k, v in first.items():
        if k.startswith(('step_', 'continuous_step_')):
            assert np.array_equal(second[k], v)
