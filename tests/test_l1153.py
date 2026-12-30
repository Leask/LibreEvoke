"""Check upstream selection and immutable training roles."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from scipy import sparse

from types import SimpleNamespace

from l1153_adapt import cost, gradient, inputs, permute, project, pullback, reencode, solve


def fixture():
    head = torch.nn.Linear(66, 66, bias=False)
    head.weight.data.copy_(torch.eye(66))
    head.gate_relu_phi = torch.ones(66)
    model = SimpleNamespace(head=head, settings=dict(token_k=64, head_chunk_size=10))
    h = np.tile(np.arange(66, dtype=float), (2, 1)).astype('e')
    data = dict(h=h, owner=np.arange(2), sizes=np.array([2]), order=np.arange(2))
    q = h.astype('f')
    q[:, :2] = 0.
    return model, data, sparse.csr_matrix(q)


def test_two_selections_and_zero():
    model, data, q = fixture()
    delta = np.zeros_like(data['h'])
    delta[:, 1] = 5.
    result = reencode(model, data, q, delta, delta * 0., 'cpu')
    assert (q != result['fixed']).nnz == 0
    assert (q != result['shuffled']).nnz == 0
    assert result['token'][0, 2] == 0.
    stat = cost(q, result['update'], np.arange(2), np.arange(66))
    assert stat['replaced'] == 2 and stat['heavier'] == 0


def test_pullback_and_held_zero():
    model, data, q = fixture()
    keys = np.array([[0, 0], [0, 1], [1, 0]])
    weights = np.array([1., -.5, 0.])
    force = pullback(q, q, keys, weights)
    np.testing.assert_allclose(force[0], .5 * np.arange(2, 66))
    z = gradient(model, data, q, force, 'cpu')
    assert not z[1].any() and np.allclose(z[0, 2:], force[0], atol=.02)
    data['owner'] = np.array([1, 0])
    with pytest.raises(ValueError):
        list(inputs(data, 2))


def test_direction_and_target_independence():
    x = np.eye(4)
    z = np.diag([1., 3., 2., 0.])
    train = np.arange(4) < 3
    a, v = solve(x, z, train)
    assert v['singular'] == 3. and v['predicted'] > 0.
    x[-1] = 1.e5
    b, w = solve(x, z, train)
    assert np.array_equal(a[:3], b[:3]) and v == w
    z[-1] = 1.
    with pytest.raises(ValueError):
        solve(x, z, train)


def test_token_permutation_respects_query():
    owners = np.repeat([3, 1, 2], 10)
    ix = permute(owners)
    assert np.array_equal(np.sort(ix), np.arange(30))
    assert np.array_equal(owners[ix], owners)


def test_terminal_selection_only():
    model, data, _ = fixture()
    h = torch.tensor(data['h'], dtype=torch.float32)
    y, ids, _ = project(model, h, torch.arange(2), 2)
    h[:, 0] = 100.
    live, _, frozen = project(model, h, torch.arange(2), 2, ids)
    assert torch.equal(frozen, y) and not torch.equal(live, y)
