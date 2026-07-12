from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'train_m1700_gradcache_canary.py'
)
SPEC = importlib.util.spec_from_file_location('m1700_gradcache', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_representation_gradient_decomposition_matches_direct() -> None:
    torch.manual_seed(4)
    direct = torch.nn.Linear(4, 3, bias=False)
    replay = copy.deepcopy(direct)
    queries = torch.randn(3, 4)
    documents = torch.randn(3, 4)

    direct_query = direct(queries)
    direct_document = direct(documents)
    direct_loss, _ = MODULE.positive_infonce(
        direct_query,
        direct_document,
    )
    direct_loss.backward()

    with torch.no_grad():
        cached_query = replay(queries)
        cached_document = replay(documents)
    loss, _, query_gradient, document_gradient = (
        MODULE.representation_gradients(cached_query, cached_document)
    )
    replay_query = replay(queries)
    replay_document = replay(documents)
    torch.autograd.backward(
        (replay_query, replay_document),
        (query_gradient, document_gradient),
    )
    assert torch.allclose(loss, direct_loss.detach())
    assert torch.allclose(replay.weight.grad, direct.weight.grad, atol=1e-6)


def test_rng_state_restore_repeats_random_draw() -> None:
    device = torch.device('cpu')
    state = MODULE.capture_rng_state(device)
    first = torch.rand(4)
    MODULE.restore_rng_state(state, device)
    second = torch.rand(4)
    assert torch.equal(first, second)
