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
    TrainingConfig,
    balance_and_df_loss,
    build_candidate_matrix,
    checkpoint_improves,
    evaluate_source_from_keys,
    parse_policies,
    select_validation_policy,
    training_loss,
)


def test_model_assignments_respect_group_budget() -> None:
    model = BalancedMultiCodePosting(
        8,
        groups=2,
        keys_per_group=4,
        adapter_rank=2,
        seed=3,
    )
    vectors = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)

    assignment, indices = model.straight_through_assignments(
        vectors,
        temperature=0.5,
    )

    assert assignment.shape == (5, 2, 4)
    assert indices.shape == (5, 2)
    assert torch.allclose(
        assignment.detach().sum(dim=-1),
        torch.ones(5, 2),
    )
    assert model.adapter_up.weight.grad is None


def test_balance_loss_detects_collapsed_keys() -> None:
    uniform = torch.full((16, 2, 4), 0.25)
    collapsed = torch.zeros_like(uniform)
    collapsed[..., 0] = 1.0

    uniform_balance, uniform_df = balance_and_df_loss(
        uniform,
        max_df_target=0.50,
    )
    collapsed_balance, collapsed_df = balance_and_df_loss(
        collapsed,
        max_df_target=0.50,
    )

    assert uniform_balance.item() == 0.0
    assert uniform_df.item() == 0.0
    assert collapsed_balance > uniform_balance
    assert collapsed_df > uniform_df


def test_training_loss_updates_codebook_and_geometry_adapter() -> None:
    model = BalancedMultiCodePosting(
        8,
        groups=2,
        keys_per_group=4,
        adapter_rank=2,
        seed=7,
    )
    queries = torch.nn.functional.normalize(torch.randn(2, 8), dim=-1)
    documents = torch.nn.functional.normalize(torch.randn(2, 4, 8), dim=-1)
    balance_documents = torch.nn.functional.normalize(
        torch.randn(8, 8),
        dim=-1,
    )
    config = TrainingConfig(
        seed=7,
        groups=2,
        keys_per_group=4,
        adapter_rank=2,
        max_steps=2,
        batch_size=2,
        candidates=4,
        teacher_top=2,
        positive_top=1,
        balance_batch=8,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        teacher_temperature=0.1,
        student_temperature=0.5,
        assignment_temperature_start=0.5,
        assignment_temperature_end=0.1,
        lambda_collision=0.5,
        lambda_rank=0.25,
        lambda_balance=1.0,
        lambda_df=5.0,
        lambda_decorrelation=0.01,
        lambda_adapter=0.01,
        max_df_target=0.5,
        eval_every=1,
        checkpoint_query_groups=2,
        checkpoint_query_probes=1,
    )

    loss, diagnostics = training_loss(
        model,
        queries,
        documents,
        balance_documents,
        config=config,
        temperature=0.5,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert diagnostics['loss'] > 0.0
    assert model.codebooks.grad is not None
    assert model.adapter_up.weight.grad is not None


def test_candidate_matrix_keeps_dense_head_and_has_no_duplicates() -> None:
    dense = np.asarray(
        [
            [0, 1, 2, 3, 4],
            [4, 3, 2, 1, 0],
        ],
        dtype=np.int32,
    )

    candidates = build_candidate_matrix(
        dense,
        document_count=10,
        candidates=6,
        teacher_top=3,
        seed=5,
    )

    assert candidates.shape == (2, 6)
    assert candidates[0, :3].tolist() == [0, 1, 2]
    assert candidates[1, :3].tolist() == [4, 3, 2]
    assert all(len(set(row.tolist())) == 6 for row in candidates)


def test_exact_posting_union_reports_dense_overlap_and_reads() -> None:
    documents = np.asarray(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )
    documents /= np.linalg.norm(documents, axis=1, keepdims=True)
    queries = np.asarray([[1.0, 0.0]], dtype=np.float32)
    dense_top = np.asarray([[0, 1, 3, 2]], dtype=np.int32)
    document_keys = np.asarray(
        [
            [[0, 1], [0, 1]],
            [[0, 1], [1, 0]],
            [[1, 0], [0, 1]],
            [[1, 0], [1, 0]],
        ],
        dtype=np.int32,
    )
    query_keys = np.asarray([[[0, 1], [0, 1]]], dtype=np.int32)
    confidence = np.asarray([[2.0, 1.0]], dtype=np.float32)

    metrics = evaluate_source_from_keys(
        query_keys=query_keys,
        query_confidence=confidence,
        document_keys=document_keys,
        queries=queries,
        documents=documents,
        dense_top256=dense_top,
        query_groups=1,
        query_probes=1,
    )

    assert metrics['dense_overlap_at_100'] == 1.0
    assert metrics['dense_overlap_at_256'] == 1.0
    assert metrics['posting_read_ratio'] == 0.5
    assert metrics['candidate_union_ratio'] == 0.5

    expanded = evaluate_source_from_keys(
        query_keys=query_keys,
        query_confidence=confidence,
        document_keys=document_keys,
        queries=queries,
        documents=documents,
        dense_top256=dense_top,
        query_groups=1,
        query_probes=1,
        document_probes=2,
    )

    assert expanded['posting_read_ratio'] == 1.0
    assert expanded['candidate_union_ratio'] == 1.0


def test_policy_selection_uses_overlap_gate_then_read_cost() -> None:
    metrics = {
        'g4_p1': {
            'dense_overlap_at_100': 0.94,
            'dense_overlap_at_256': 0.89,
            'posting_read_ratio': 0.04,
        },
        'g6_p1': {
            'dense_overlap_at_100': 0.96,
            'dense_overlap_at_256': 0.91,
            'posting_read_ratio': 0.06,
        },
        'g8_p1': {
            'dense_overlap_at_100': 0.97,
            'dense_overlap_at_256': 0.92,
            'posting_read_ratio': 0.08,
        },
    }

    assert select_validation_policy(metrics) == 'g6_p1'
    assert parse_policies('4x1,6x1,6x1') == ((4, 1), (6, 1))


def test_checkpoint_gate_rejects_loss_only_or_single_overlap_gain() -> None:
    baseline = {
        'dense_overlap_at_100': 0.80,
        'dense_overlap_at_256': 0.70,
        'posting_read_ratio': 0.05,
        'max_df_ratio': 0.03,
    }
    only_o100 = {
        **baseline,
        'dense_overlap_at_100': 0.81,
    }
    both = {
        **only_o100,
        'dense_overlap_at_256': 0.71,
    }

    assert checkpoint_improves(only_o100, baseline) is False
    assert checkpoint_improves(both, baseline) is True
