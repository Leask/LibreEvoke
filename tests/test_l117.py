"""Transport, disjoint pools, block isolation and matched controls."""

from itertools import permutations, product
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l117_audit import audit
from l117_bound import optimum
from l117_null import expected, placebos
from l117_steps import BLOCKS, direction, learn, partition, pools, strict, validate
from l117_witness import expand, select


def test_ownership_and_no_family_leak():
    family = np.repeat(np.arange(30), 2)
    pairs = np.array([[0, i, j] for i in range(60) for j in range(i)])
    db = dict(family=family, pairs=pairs, edges=np.column_stack([pairs[:, 0], pairs]))
    bucket, owner = partition(db, 11702)
    seen = []
    for k in range(len(BLOCKS)):
        seen.extend(np.flatnonzero(owner == k))
        split = list(pools(db, bucket, owner, 11702, k))
        used = set(family[pairs[owner == k, 1:]].ravel())
        for n, extra in enumerate(expand(db, bucket, 11702, k)):
            assert set(split[n]) | set(split[2]) <= set(extra)
            current = set(family[pairs[extra, 1:]].ravel())
            assert not current.intersection(used)
            assert not current.intersection(family[pairs[split[1 - n], 1:]].ravel())
        for ix in split:
            current = set(family[pairs[ix, 1:]].ravel())
            assert not current.intersection(used)
            used.update(current)
    assert sorted(seen) == list(range(len(pairs)))


def test_peak_matches_brute_force_before_rounding():
    rng = np.random.default_rng(11)
    cap = rng.integers(1, 12, size=(500, 8)) / 64.
    grid = np.full(500, 2. ** -10)
    x = rng.normal(size=cap.shape)
    x[0] = 0.
    i, j, full = direction(x, cap, grid)
    r = np.arange(len(x))
    peak = np.minimum(cap[r, i], cap[r, j])
    scores = (x[:, :, None] - x[:, None, :]) * np.minimum(cap[:, :, None], cap[:, None, :])
    np.testing.assert_allclose((x[r, i] - x[r, j]) * peak, scores.max((1, 2)))
    assert full[0] == 0.
    assert (full[1:] <= peak[1:]).all() and (full[1:] > peak[1:] / 2.).all()
    validate(np.ones_like(x), cap, grid, (i, j, full))
    with pytest.raises(ValueError):
        validate(np.ones_like(x), cap, grid, (i, j, full + grid))


def test_noop_and_minimal_step():
    net = np.array([[0, 0], [-1, -1], [1, 1], [1, 1], [1, 2]])
    harm = np.zeros_like(net)
    harm[3, 0] = 1
    assert strict(net, harm).tolist() == [0, 0, 1, 2, 2]


def test_training_labels_cannot_change_own_block():
    rng = np.random.default_rng(117)
    x = rng.normal(size=(150, 3))
    z = rng.normal(size=x.shape)
    block = np.arange(len(x)) % 5
    gain = rng.integers(-1, 2, (len(x), 2))
    active = np.ones(len(x), bool)
    active[-1] = False

    def fit(g):
        return learn(x, z, (np.ones(len(x)), None, g, None), active, block, 0)

    steps, y = fit(gain)
    gain[block == 1] *= -1
    other, pred = fit(gain)
    assert np.array_equal(steps[block == 1], other[block == 1])
    assert np.array_equal(y[block == 1], pred[block == 1])
    assert not np.array_equal(y[block == 2], pred[block == 2])
    assert not steps[-1].any()
    assert not fit(np.zeros_like(gain))[0].any()


def test_expected_matches_exact_shared_permutations():
    rng = np.random.default_rng(11171)
    row = np.array([0, 1, 0, 2, 2, 4, 4, 1, 3, 1, 4, 5, 0, 5])
    code = np.array([0, 0, 0, 1, 1, 2])
    step = np.array([2, 0, 0, 1, 2, 0])
    for _ in range(25):
        hits = rng.random((len(row), 3)) > .5
        exact, mixed = expected(hits, row, code, step)
        brute = []
        for a, b in product(permutations(step[:3]), permutations(step[3:5])):
            action = np.array([*a, *b, 0])
            side = hits[np.arange(len(row)), action[row]]
            brute.append(side.reshape(-1, 2).all(1))
        np.testing.assert_allclose(exact, np.mean(brute, axis=0))
        assert mixed == (row != 5).sum()


def test_matched_budget_and_gate_placebos():
    row = np.array([0, 1, 2, 3, 4, 5, 4, 5])
    size = np.array([.125, .125, .125, .25, .125, .125])
    eligible = np.array([1, 1, 1, 1, 1, 0], bool)
    step = np.array([1, 2, 0, 1, 0, 0])
    hits = np.zeros((len(row), 3), bool)
    hits[:, 1] = True
    controls = placebos(hits, row, size, eligible, step)
    assert controls['joint'][1] == 3
    assert controls['dose'][1] == 2
    assert controls['gate'][1] == 3
    assert not controls['dose'][0].any()
    assert controls['joint'][0][1] == pytest.approx(1. / 3.)
    step[5] = 1
    with pytest.raises(ValueError):
        placebos(hits, row, size, eligible, step)


def test_states_distinguish_missing_from_explicit_veto():
    q = np.ones((6, 2))
    data = dict(row=np.array([0, 2, 3, 4, 5]), cap=q / 4.,
                grid=np.full(6, 2. ** -10), live=np.ones(5, bool),
                gap=np.array([1., 1., .05, -.05, -.10]), span=np.ones(5),
                x=np.column_stack([[1., 1., -1., 1., 1.], np.zeros(5)]))
    move = (np.zeros(6, int), np.ones(6, int), np.array([0.] + [.125] * 5))
    selected = select(q, data, move, np.arange(5))
    assert selected[:, 3].tolist() == list(range(6))


def test_eligible_oracle_is_label_only_and_bounds_observed_wins():
    q = np.ones((6, 2))
    f = dict(q=q, row=np.arange(6), g=np.arange(3), alpha=1.,
             x=np.array([[1., 0.], [0., 0.]] * 3),
             lex=np.array([[-1.05, .1], [-1.05, .1], [-1.05, .1]]))
    move = np.column_stack([np.zeros(6), np.ones(6), np.full(6, .125), np.arange(6)])
    move[0, 2] = 0.
    win, totals = audit(f, np.arange(3), move)
    assert win['forward_bound'].tolist() == [0., 1., 1.]
    assert win['rule'].tolist() == [0., 0., 1.]
    assert (win['signed_bound'] >= win['forward_bound']).all()
    assert totals['exposure'].tolist() == [1] * 6


def test_shared_score_exact_on_small_graphs():
    rng = np.random.default_rng(11723)
    # Include repeated edges, opposite orientations and disconnected pieces.
    for width in (2, 3, 5):
        actions = np.array(list(product(range(width), repeat=5)))
        for _ in range(24):
            edges = np.array([rng.choice(5, 2, replace=False) for _ in range(10)])
            hits = rng.random((20, width)) > .35
            wins = hits[np.arange(20), actions[:, edges.ravel()]]
            best = wins.reshape(len(actions), 10, 2).all(2).sum(1).max()
            assert optimum(edges, hits)[0] == best


def test_only_a_shared_compromise_can_require_half():
    edges = np.array([[0, 1], [2, 0]])
    hits = np.array([[0, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 0]], bool)
    assert optimum(edges, hits)[0] == 2
    assert optimum(edges, hits[:, [0, 2]])[0] == 1
