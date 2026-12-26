"""Component isolation, double differences, counterfactuals and retrieval edges."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

import l111_eval
from l111_data import crossed, partition
from l111_eval import extract
from l111_pairs import calibrate, diagnostic, margins, project, radial, targets, weights
from l111_review import possible
from l111_train import edges


def test_crossed_direction_excludes_one_sided_and_ties():
    labels = {1: {'a': .1, 'b': 1}, 2: {'a': 1, 'b': 0},
              3: {'a': 0, 'b': 0}, 4: {'b': 1}}
    names = {1: 'red coat', 2: 'blue coat', 3: 'coat', 4: 'shirt'}
    assert list(crossed(labels, names)) == [(1, 2, 'b', 'a')]
    names[2] = 'COAT red'
    assert not list(crossed(labels, names))


def test_component_split():
    e = np.arange(120).reshape(30, 4)
    items = [f'title {j}' for j in range(120)]
    items[6] = items[2]
    e[3, 0] = e[2, 1]
    groups = partition(e, list(range(120)), items)
    lookup = {tuple(row): c for edges_in_split, ids in groups.values()
              for row, c in zip(edges_in_split, ids, strict=True)}
    assert lookup[tuple(e[0])] == lookup[tuple(e[1])]
    assert lookup[tuple(e[2])] == lookup[tuple(e[3])]
    assert sum(len(np.unique(g)) for _, g in groups.values()) == len(set(lookup.values()))


def test_weighted_orthogonality_and_bias():
    rng = np.random.default_rng(1)
    s, l = rng.normal(size=(2, 10, 2))
    w = weights(np.array([1, 2] + [3] * 8))
    assert w[:2].sum() == pytest.approx(2 / 3)
    _, t = targets(s, l, w, .2)
    np.testing.assert_array_equal(t['X'][:, 0], t['X'][:, 1])
    for k in ('X', 'N', 'O'):
        np.testing.assert_allclose(project(s, l, t[k], w), 0., atol=1.e-11)
    offset = rng.normal(size=(len(w), 1)) * np.array([1., -1.])
    assert (t['X'] * offset).sum() == pytest.approx(0.)
    np.testing.assert_allclose(project(s, s, 2 * s, w), 2 * s, atol=1.e-11)


def test_radial_control_recovers_scaling():
    base = sparse.csr_matrix([[1., .5], [0., 2.], [0., 0.]], dtype='f')
    learned = base.copy()
    learned.data = np.array([.75, .375, 2.5], dtype='f')
    np.testing.assert_array_equal(radial(base, learned).toarray(), learned.toarray())
    learned.data[:2] = [1.1, .3]
    np.testing.assert_allclose(radial(base, learned).toarray()[0], [1., .5])


def test_graph_matches_four_dots_with_empty_edges():
    q = sparse.csr_matrix([[.5, 0., 1.], [0., .25, 0.]], dtype='f')
    d = sparse.csr_matrix([[0., .2, 0.], [1., 0., 2.]], dtype='f')
    e = np.array([[0, 1, 0, 1], [1, 0, 0, 1]])
    left, right, cols = edges(q, d, e)
    values = np.bincount(cols, q.data[left] * d.data[right], minlength=8).reshape(-1, 2, 2)
    np.testing.assert_allclose(margins(q, d, e), values[:, :, 0] - values[:, :, 1])


def test_both_directions_and_net_changes():
    sem = np.array([[1., -1.], [1., 1.], [0., 0.]])
    g = np.array([0, 1, 2])
    assert calibrate(sem, sem, g, 1.)['factor'] == 1.
    rows = diagnostic(sem, sem, sem * 10., .001)
    fixed, net = extract(rows, g)
    np.testing.assert_array_equal(fixed[:, 0], [0., 1., 0.])
    np.testing.assert_array_equal(net, [0., 0.])
    rows = diagnostic(sem, sem, np.array([[1., 1.], [-1., 1.], [0., 0.]]), .01)
    np.testing.assert_array_equal(extract(rows, g)[1], [.5, -.5])


def test_calibration_loader_before_hold(monkeypatch):
    calls = []

    def fake_read(name):
        calls.append(name)
        return None, None

    def stop_after_loading():
        raise RuntimeError('loaded lexical matrices')

    monkeypatch.setattr(l111_eval, 'side', lambda *args: {})
    monkeypatch.setattr(l111_eval, 'read', fake_read)
    monkeypatch.setattr(l111_eval, 'weights', lambda *_: None)
    monkeypatch.setattr(l111_eval, 'lexical', stop_after_loading)
    with pytest.raises(RuntimeError, match='loaded lexical matrices'):
        l111_eval.crossed({'stats': {'calibration': {'alpha': 1.}}}, {})
    assert calls == ['cal', 'fit']


def test_fusion_feasibility_strict_boundary():
    s = np.array([[1., -1.], [1., -1.], [0., 1.], [1., 1.], [-1., -2.]])
    l = np.array([[-1., 2.], [-1., 1.], [0., 1.], [-3., -5.], [1., 1.]])
    np.testing.assert_array_equal(possible(s, l), [True, False, False, True, True])


def test_query_box_shared_conflicts_and_safeguard():
    from l111_reach import solve

    x = np.array([[.1], [-.1], [-.1]])
    m = np.array([-.004, -.008, .01])
    u = solve(x, m, np.ones(3, dtype=bool))
    assert (m[:2] + x[:2] @ u > 0).sum() == 1
    assert 0. < u[0] <= .25
    assert m[2] + x[2] @ u > 0
    np.testing.assert_array_equal(solve(x, m, np.zeros(3, dtype=bool)), [0.])


def test_query_oracle_can_fix_two_reversed_directions():
    from l111_reach import reach

    q = sparse.csr_matrix([[1., 1.], [1., 1.]], dtype='f')
    d = sparse.eye(2, format='csr', dtype='f')
    e = np.array([[0, 1, 0, 1]])
    result = reach(q, d, e, np.array([[-.125, -.125]]), np.ones(1))
    assert result['base'] == 0.
    assert result['individual_cap'] == result['shared'] == 1.
    assert result['queries'] == 2
    impossible = reach(q, d, e, np.array([[-.5, -.5]]), np.ones(1))
    assert impossible['individual_cap'] == 0.


def test_directional_loss_bound_and_zero_overlap():
    from l111_query import normalize, risk

    p = torch.tensor(normalize(np.array([[2., -1.], [0., 0.], [-5., 3.]])))
    w = torch.ones(3, dtype=p.dtype) / 3
    r = torch.tensor([[1., 2.], [7., 7.], [3., 5.]], dtype=p.dtype)
    assert risk('P', p, r, w) < 1.e-12
    assert risk('D', p, r, w) > .1
    assert (p[1] == 0).all()
    assert risk('N', p, r, w) == risk('P', p, r, w)


def test_origin_groups_cancel_only_opposing_contributions():
    from l111_origins import movable

    x = np.array([[1., -1., 2.], [-1., -1., -2.]])
    np.testing.assert_allclose(movable(x, [4, 4, 7]), [2., 4.])
    np.testing.assert_allclose(movable(x, [4, 5, 7]), [4., 4.])
    np.testing.assert_allclose(movable(x, [4, 7, 4]), [4., 4.])
