"""Endpoint symmetry, anti-leakage and bilateral evidence."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l118_audit import confirmations
from l118_gap import ordinary, totals
from l118_repeat import neighbors
from l118_score import decision, policies
from l118_sign import alternative, features, learn, observe, states


def test_distinguish_no_exposure_from_two_harmful_directions():
    data = dict(row=np.repeat(np.arange(6), 2), gap=np.ones(12) * .05,
                x=np.column_stack([np.tile([1., -1.], 6), np.zeros(12)]),
                span=np.ones(12), live=np.ones(12, bool),
                families=np.arange(24).reshape(-1, 2))
    data['families'][6:8] = [[0, 1], [0, 2]]
    data['gap'][4:6] = 1.
    data['gap'][10:] = [-.05, 1.]
    size = np.array([0.] + [.125] * 5)
    move = (np.zeros(6, int), np.ones(6, int), size)
    b = observe(data, np.r_[0:2, 4:12], move)
    assert states(data, size, b).tolist() == [0, 1, 2, 5, 6, 7]


def test_pair_order_must_not_determine_abstention():
    rng = np.random.default_rng(118)
    n = 120
    q = rng.uniform(.1, .3, (n, 4))
    data = dict(row=np.repeat(np.arange(n), 5), gap=rng.normal(0, .02, n * 5),
                x=rng.normal(size=(n * 5, 4)), span=np.full(n * 5, 3.),
                live=np.ones(n * 5, bool))
    x, y = np.zeros(n, int), np.ones(n, int)
    pos = x, y, np.full(n, .03125)
    neg = y, x, pos[2]
    a = observe(data, np.arange(5 * n), pos)
    b = observe(data, np.arange(5 * n), neg)
    u = features(q, pos, a, a)
    v = features(q, neg, b, b)
    np.testing.assert_allclose(u[0], -v[0])
    np.testing.assert_allclose(u[1], v[1])
    train = np.ones(n, bool)
    block = np.arange(n) % 5
    pred, _ = learn([u, u, v], a, train, block, np.random.default_rng(0))
    np.testing.assert_allclose(pred[:, 0, 0], -pred[:, 2, 0], atol=1.e-12)
    np.testing.assert_allclose(pred[:, 0, 1], pred[:, 2, 1], atol=1.e-12)
    for name in ('u', 'v'):
        a[name][block == 1] *= -1
    other, _ = learn([u, u, v], a, train, block, np.random.default_rng(0))
    np.testing.assert_array_equal(pred[block == 1], other[block == 1])
    assert not np.array_equal(pred[block == 2], other[block == 2])


def test_random_control_keeps_mass_and_excludes_same_pair():
    rng = np.random.default_rng(118)
    cap = np.zeros((600, 6))
    cap[:, :4] = .125
    cap[0, 2:] = 0.
    move = np.full(600, 3), np.zeros(600, int), np.full(600, .125)
    move[0][0] = 1
    (x, y, mass), available = alternative(cap, move, rng)
    np.testing.assert_array_equal(move[2], mass)
    assert not available[0] and available[1:].all()
    assert x[0] == 1 and y[0] == 0
    assert set(zip(x[1:], y[1:])) == {(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)}


def test_gate_can_reject_even_with_nonzero_direction():
    d = dict(state=np.array([0, 1, 2, 7, 6]), pred=np.zeros((5, 4, 2)),
             evidence=np.zeros((5, 4)))
    d['pred'][:, 0] = [[1, 0], [-1, 0], [-.5, -.6], [.5, 0.], [-.5, -.3]]
    d['evidence'][3, 3] = 1.
    p = policies(d)
    assert p['fit'].tolist() == [0, 0, 2, 1, 2]
    assert p['gate'].tolist() == [0, 0, 0, 1, 2]
    assert p['rule'].tolist() == [0, 0, 0, 2, 0]
    assert p['gate_flip'].tolist() == [0, 0, 0, 2, 1]


def test_stay_cannot_pass_on_silent_or_one_sided_evidence():
    evidence = dict(ci=[-.03, -.01], linked=-.01, excluding_largest=-.01)
    flat = dict(ci=[0., 0.], linked=0., excluding_largest=0., mean=0.)
    comp = {'fit:original': flat, 'gate:frozen': flat,
            'stay1:frozen': evidence, 'stay2:frozen': flat}
    pooled = dict(fit=0, original=0, gate=0, frozen=5, stay1=2, stay2=5)
    stats = dict(comparisons=comp, pooled=pooled, repeats=[])
    assert not decision(stats)['stay']
    comp['stay2:frozen'] = evidence
    pooled['stay2'] = 3
    assert decision(stats)['stay'] and not decision(stats)['advance']


def test_nearest_endpoints_only_use_fresh_legal_slots():
    q = np.tile([.2, .1, .201, .103, .05], (3, 1))
    c = np.full_like(q, .02)
    c[1, 3:] = 0.
    c[2, 2:] = 0.
    move = np.zeros(3, int), np.ones(3, int), np.full(3, .01)
    out = neighbors(q, c, move)
    assert out[:, 0].tolist() == [2, 3, 2, 3]
    assert out[:, 1].tolist() == [2, 2, 0, 1]
    assert out[:, 2].tolist() == [0, 1, 0, 1]


def test_no_corroboration_for_shared_silence_or_sign_conflict():
    d = dict(state=np.array([2, 6, 6, 7, 7, 7]), confirm=np.array([2, 2, 6, 7, 7, 4]),
             confirm_sign=np.array([1, 1, 2, 2, 1, 1]), pred=np.zeros((6, 4, 2)),
             evidence=np.zeros((6, 4)))
    d['evidence'][3:, 2] = 1
    stay, move = confirmations(d)
    assert np.flatnonzero(stay).tolist() == [2]
    assert np.flatnonzero(move).tolist() == [4]


def test_ordinary_excludes_reverse_order_and_other_queries():
    db = dict(family=np.arange(70000), pairs=np.array([[0, 5, 6], [10, 6, 5], [0, 8, 6],
                                                       [0, 65432, 65789]], dtype=np.int32),
              edges=np.array([[1, 2, 5, 6], [8, 9, 65789, 65432]], dtype=np.int32))
    assert ordinary(db).tolist() == [False, False, True, False]


def test_conditional_component_rates_keep_zero_sensitivity_out():
    result = totals(np.array([0, 0, 1, 2]), np.arange(3), np.array([1, 3, 1, 0]),
                    np.array([[1, 1], [0, 2], [1, 0], [0, 0]]))
    assert result['events'] == 5 and result['groups'] == 2
    assert result['mean'] == [.625, .375]
