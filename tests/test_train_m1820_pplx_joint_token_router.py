from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from audit_m1800_token_routed_payload import TokenRoutes
from train_m1820_pplx_joint_token_router import (
    PPLXPool,
    TrainConfig,
    candidate_dense_depth,
    decide,
    distillation_loss,
    pooling_parity,
    pplx_quantize,
    route_df_vector,
    straight_through_topk,
)


def test_pplx_quantize_matches_hard_tanh_shape() -> None:
    values = torch.tensor([[-1.0, 0.0, 1.0]])
    quantized = pplx_quantize(values)
    assert quantized.tolist() == [[-97.0, 0.0, 97.0]]


def test_candidate_dense_depth_keeps_random_negative_space() -> None:
    assert candidate_dense_depth(72, candidates=8, teacher_top=6) == 64
    assert candidate_dense_depth(1000, candidates=16, teacher_top=12) == 256


def test_straight_through_topk_is_sparse_and_has_gradient() -> None:
    logits = torch.tensor(
        [[1.0, 3.0, 2.0, -1.0]],
        requires_grad=True,
    )
    routes = straight_through_topk(logits, topk=2, temperature=0.5)
    assert torch.count_nonzero(routes.detach()) == 2
    assert torch.allclose(routes.detach().sum(dim=-1), torch.ones(1))
    routes.square().sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_distillation_loss_prefers_teacher_order() -> None:
    config = TrainConfig(
        phase='signal',
        seed=1,
        router_keys=4,
        payload_dims=2,
        query_topk=1,
        document_topk=2,
        steps=1,
        batch_size=1,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        assignment_temperature=0.1,
        teacher_temperature=0.1,
        student_temperature=0.1,
        rank_margin=0.05,
        lambda_rank=0.25,
        lambda_score=0.25,
        lambda_balance=0.0,
        lambda_global_load=0.0,
        max_df_target=0.05,
        milestones=(1,),
    )
    teacher = torch.tensor([[3.0, 2.0, 1.0]])
    diagnostics = {
        'balance': torch.tensor(0.0),
        'global_load': torch.tensor(0.0),
    }
    aligned, _ = distillation_loss(
        teacher.clone(),
        teacher,
        diagnostics,
        config=config,
    )
    reversed_loss, _ = distillation_loss(
        teacher.flip(-1),
        teacher,
        diagnostics,
        config=config,
    )
    assert aligned < reversed_loss


def test_route_df_vector_counts_unique_documents() -> None:
    routes = TokenRoutes(
        keys=np.asarray(
            [
                [[[0], [0]]],
                [[[0], [1]]],
                [[[2], [-1]]],
            ],
            dtype=np.int32,
        ).reshape(3, 2, 1),
        weights=np.ones((3, 2, 1), dtype=np.float32),
        mask=np.asarray(
            [[True, True], [True, True], [True, False]],
            dtype=np.bool_,
        ),
    )
    ratios = route_df_vector(routes, 3)
    assert np.allclose(ratios, [2 / 3, 1 / 3, 1 / 3])


def test_pooling_parity_recovers_untruncated_roots() -> None:
    states = np.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 1.0], [0.0, 0.0]],
        ],
        dtype=np.float16,
    )
    mask = np.asarray([[True, True], [True, False]], dtype=np.bool_)
    values = torch.from_numpy(states).float()
    valid = torch.from_numpy(mask).float()
    pooled = (values * valid[..., None]).sum(dim=1)
    pooled /= valid.sum(dim=1, keepdim=True)
    roots = torch.nn.functional.normalize(
        pplx_quantize(pooled),
        dim=-1,
    ).numpy()
    states[:, 0] = roots.astype(np.float16)
    pool = PPLXPool(
        query_roots=roots,
        document_roots=roots,
        query_states=states,
        query_mask=mask,
        document_states=states,
        document_mask=mask,
        query_coverage=np.ones(2, dtype=np.float32),
        document_coverage=np.ones(2, dtype=np.float32),
        candidates=np.zeros((2, 1), dtype=np.int32),
        dense_top256=np.zeros((2, 1), dtype=np.int32),
    )
    result = pooling_parity(pool)
    assert result['query_cosine'] > 0.999999
    assert result['document_cosine'] > 0.999999


def _evaluation(direct: float, upper: float) -> dict[str, object]:
    return {
        'direct_vs_dense': {'overlap_at_100': direct},
        'dense_candidate_upper': {'overlap_at_100': upper},
        'cost': {'decoded_payload_bytes_mean': 100.0},
    }


def test_signal_decision_requires_non_initial_gain() -> None:
    args = type(
        'Args',
        (),
        {
            'phase': 'signal',
            'signal_min_gain': 0.05,
            'signal_upper_floor': 0.80,
            'capacity_direct_floor': 0.95,
            'capacity_upper_floor': 0.99,
            'lambda_global_load': 0.0,
        },
    )()
    evaluations = [
        {'step': 0, 'evaluation': _evaluation(0.40, 0.75)},
        {'step': 10, 'evaluation': _evaluation(0.46, 0.81)},
    ]
    decision, step, gate = decide(evaluations, args=args)
    assert decision == 'authorize_m1820_capacity_expansion'
    assert step == 10
    assert all(gate.values())
