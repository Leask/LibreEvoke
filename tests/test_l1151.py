"""Check token pooling, gradient and support accounting."""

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

from l1151_prehead import compare, pool, replay, truncate


def test_pool_repeated_peaks_and_cap():
    v = torch.tensor([[2., -1.], [1., 4.], [2., 1.]], requires_grad=True)
    cols = torch.tensor([[0, 1], [0, 2], [0, 2]])
    out = pool(v, cols, torch.tensor([0, 0, 1]), 2, torch.tensor([1., -1., 2.]), 1)
    assert torch.equal(out[0], torch.tensor([0., 0., 8.]))
    assert out[1].sum() == 2.
    out[0].sum().backward()
    assert v.grad[1, 1] == 2. and v.grad[0, 0] == 0.


def test_replay_chunks_and_gradient():
    head = torch.nn.Linear(4, 4, bias=False)
    head.weight.data.copy_(torch.eye(4))
    head.gate_relu_phi = torch.ones(4)
    inp = torch.eye(4, requires_grad=True)
    owners = torch.tensor([0, 0, 1, 1])
    conf = dict(token_k=2, head_chunk_size=1)
    out = replay(head, conf, inp, owners, 2)
    conf['head_chunk_size'] = 4
    assert torch.equal(out, replay(head, conf, inp, owners, 2))
    out.sum().backward()
    assert torch.equal(inp.grad, torch.eye(4))


def test_same_traffic_is_not_same_support():
    x = torch.ones(2, 65)
    old = truncate(x)
    x[0, 64] = 2.
    new = truncate(x)
    stats = compare(old, new, np.ones(65, dtype=int))
    assert stats['traffic_changes'] == 0 and stats['replaced'] == 1
    assert stats['changed_queries'] == 1 and stats['changed'] == 2
    with pytest.raises(ValueError):
        compare(old, sparse.csr_matrix(new.shape), np.ones(65))
