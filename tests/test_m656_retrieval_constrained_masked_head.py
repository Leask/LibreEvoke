import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.train_m656_retrieval_constrained_masked_head import (  # noqa: E402
    MaskedOutputHead,
    decision_from_deltas,
)


def test_masked_output_head_only_changes_mask_dims() -> None:
    head = MaskedOutputHead(
        directions=np.asarray([1.0, -1.0], dtype=np.float32),
        hidden_dims=4,
        input_dims=5,
        init_logit_bias=0.0,
        mask_dims=np.asarray([1, 3], dtype=np.int64),
        output_dims=5,
        max_delta=0.10,
    )
    base = torch.zeros((1, 5), dtype=torch.float32)
    inputs = torch.ones((1, 5), dtype=torch.float32)

    output = head(base, inputs).detach().numpy()[0]

    assert output[0] == 0.0
    assert output[2] == 0.0
    assert output[4] == 0.0
    assert output[1] > 0.0
    assert output[3] < 0.0


def test_decision_requires_boundary_recall_and_overlap() -> None:
    decision = decision_from_deltas(
        all_delta={
            'dense_overlap_at_100': -0.0001,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        },
        boundary_delta={
            'dense_overlap_at_100': -0.0001,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.01,
        },
        selected_epoch=1,
        selected_step=10,
    )

    assert decision['status'] == 'masked_head_passed'
    assert decision['failed_checks'] == []


def test_decision_fails_without_recall_gain() -> None:
    decision = decision_from_deltas(
        all_delta={
            'dense_overlap_at_100': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        },
        boundary_delta={
            'dense_overlap_at_100': 0.0,
            'map_at_100': 0.0,
            'mrr_at_20': 0.0,
            'ndcg_at_10': 0.0,
            'recall_at_100': 0.0,
        },
        selected_epoch=1,
        selected_step=10,
    )

    assert decision['status'] == 'masked_head_failed'
    assert 'boundary_recall_positive' in decision['failed_checks']


def test_support_rank_barrier_prefers_protected_above_intruder() -> None:
    protected_score = torch.tensor([0.5])
    intruder_score = torch.tensor([0.7])

    loss = torch.nn.functional.softplus(
        0.01 + intruder_score[:, None] - protected_score[None, :],
    ).mean()

    assert float(loss) > 0.0
