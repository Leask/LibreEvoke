from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from train_m1600_balanced_discrete_posting import (  # noqa: E402
    BalancedMultiCodePosting,
)
from train_m1600_balanced_query_router import (  # noqa: E402
    QueryKeyRouter,
    greedy_teacher_keys,
    router_loss,
)


def test_router_initialization_is_exactly_the_frozen_source() -> None:
    source = BalancedMultiCodePosting(
        8,
        groups=2,
        keys_per_group=4,
        adapter_rank=2,
        seed=11,
    )
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    router = QueryKeyRouter(source, rank=2)
    queries = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)

    routed, residual = router(queries)
    expected = source.logits(queries).flatten(1)

    assert torch.equal(routed, expected)
    assert torch.count_nonzero(residual) == 0


def test_greedy_teacher_prefers_head_coverage_per_read() -> None:
    document_keys = np.asarray(
        [
            [[0], [0]],
            [[1], [1]],
            [[2], [2]],
            [[3], [3]],
        ],
        dtype=np.int32,
    )
    costs = np.ones(8, dtype=np.int32)
    dense_top = np.asarray([0, 1, 2, 3], dtype=np.int32)

    selected = greedy_teacher_keys(
        dense_top,
        document_keys,
        costs,
        keys_per_group=4,
        read_budget=2,
    )

    assert len(selected) == 2
    assert selected[0][1] == 10.0
    assert all(key_id in {0, 1, 2, 3, 4, 5, 6, 7} for key_id, _ in selected)


def test_router_loss_handles_fewer_selected_keys_than_requested() -> None:
    logits = torch.randn(2, 8, requires_grad=True)
    target = torch.zeros(2, 8)
    target[:, 0] = 1.0
    selected = target.bool()
    residual = torch.zeros_like(logits, requires_grad=True)

    loss, diagnostics = router_loss(
        logits,
        residual,
        target,
        selected,
        positive_keys=4,
        hard_negatives=3,
        student_temperature=1.0,
        lambda_pair=0.5,
        lambda_residual=1.0e-4,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert diagnostics['pair'] > 0.0
    assert logits.grad is not None
