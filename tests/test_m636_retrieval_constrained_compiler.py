import argparse
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.research_sae_m549u_official_root_compiler import build_compiler
from scripts.train_m636_retrieval_constrained_compiler import final_gate_decision
from scripts.train_m636_retrieval_constrained_compiler import gate_decision
from scripts.train_m636_retrieval_constrained_compiler import baseline_support_losses
from scripts.train_m636_retrieval_constrained_compiler import boundary_preservation_loss
from scripts.train_m636_retrieval_constrained_compiler import retrieval_losses
from scripts.train_m636_retrieval_constrained_compiler import serializable_config


def compiler_args() -> argparse.Namespace:
    return argparse.Namespace(
        active_bucket_count=4,
        active_dims=4,
        active_lock_margin=1.0e-8,
        bucket_scale_limit=0.2,
        compiler_mode='active_locked_bucket_delta',
        delta_hidden_dims=2,
        delta_scale=0.03,
        dropout=0.0,
        init_gamma=1.0,
        learn_gamma=True,
        tail_identity_dims=4,
    )


def test_retrieval_losses_prefer_positive_scores() -> None:
    labels = torch.tensor([1.0, 0.0, 0.0])
    good = torch.tensor([2.0, 0.0, -1.0])
    bad = torch.tensor([0.0, 2.0, -1.0])

    good_listwise, good_pairwise = retrieval_losses(
        hard_negatives=2,
        labels=labels,
        margin=0.1,
        scores=good,
        temperature=0.1,
    )
    bad_listwise, bad_pairwise = retrieval_losses(
        hard_negatives=2,
        labels=labels,
        margin=0.1,
        scores=bad,
        temperature=0.1,
    )

    assert good_listwise < bad_listwise
    assert good_pairwise < bad_pairwise


def test_baseline_support_loss_penalizes_core_displacement() -> None:
    labels = torch.tensor([0.0, 0.0, 1.0, 0.0])
    baseline = torch.tensor([4.0, 3.0, 2.0, 1.0])
    preserved = torch.tensor([4.0, 3.0, 2.0, 1.0])
    displaced = torch.tensor([0.0, 3.0, 2.0, 5.0])

    preserved_loss = baseline_support_losses(
        baseline_scores=baseline,
        core_k=1,
        labels=labels,
        margin=0.0,
        min_weight=0.0,
        rank_mode='best_positive',
        safe_slack_window=0,
        scores=preserved,
        top_k=2,
    )
    displaced_loss = baseline_support_losses(
        baseline_scores=baseline,
        core_k=1,
        labels=labels,
        margin=0.0,
        min_weight=0.0,
        rank_mode='best_positive',
        safe_slack_window=0,
        scores=displaced,
        top_k=2,
    )

    assert (
        displaced_loss['support_preservation']
        > preserved_loss['support_preservation']
    )


def test_boundary_preservation_loss_penalizes_teacher_displacement() -> None:
    teacher = torch.tensor([4.0, 3.0, 2.0, 1.0])
    preserved = torch.tensor([4.0, 3.0, 2.0, 1.0])
    displaced = torch.tensor([0.0, 3.0, 2.0, 5.0])

    preserved_loss = boundary_preservation_loss(
        core_k=1,
        margin=0.0,
        scores=preserved,
        teacher_scores=teacher,
        top_k=2,
    )
    displaced_loss = boundary_preservation_loss(
        core_k=1,
        margin=0.0,
        scores=displaced,
        teacher_scores=teacher,
        top_k=2,
    )

    assert displaced_loss > preserved_loss


def test_baseline_support_loss_downweights_far_positive() -> None:
    labels = torch.tensor([0.0, 0.0, 0.0, 1.0])
    baseline = torch.tensor([4.0, 3.0, 2.0, 1.0])
    scores = torch.tensor([4.0, 3.0, 2.0, 1.0])

    output = baseline_support_losses(
        baseline_scores=baseline,
        core_k=1,
        labels=labels,
        margin=0.0,
        min_weight=0.0,
        rank_mode='best_positive',
        safe_slack_window=1,
        scores=scores,
        top_k=2,
    )

    assert float(output['best_positive_baseline_rank']) == 4.0
    assert float(output['retrieval_weight']) == 0.0


def test_missing_positive_mode_ignores_already_found_positives() -> None:
    labels = torch.tensor([1.0, 0.0, 0.0, 0.0])
    baseline = torch.tensor([4.0, 3.0, 2.0, 1.0])
    scores = torch.tensor([4.0, 3.0, 2.0, 1.0])

    output = baseline_support_losses(
        baseline_scores=baseline,
        core_k=2,
        labels=labels,
        margin=0.0,
        min_weight=0.0,
        rank_mode='missing_positive',
        safe_slack_window=2,
        scores=scores,
        top_k=2,
    )

    assert float(output['best_positive_baseline_rank']) == 1.0
    assert float(output['retrieval_weight']) == 0.0


def test_missing_positive_mode_targets_boundary_positive() -> None:
    labels = torch.tensor([1.0, 0.0, 0.0, 1.0])
    baseline = torch.tensor([4.0, 3.0, 2.0, 1.0])
    scores = torch.tensor([4.0, 3.0, 2.0, 1.0])

    output = baseline_support_losses(
        baseline_scores=baseline,
        core_k=2,
        labels=labels,
        margin=0.0,
        min_weight=0.0,
        rank_mode='missing_positive',
        safe_slack_window=4,
        scores=scores,
        top_k=2,
    )

    assert float(output['best_positive_baseline_rank']) == 1.0
    assert float(output['missing_positive_baseline_rank']) == 4.0
    assert 0.0 < float(output['retrieval_weight']) < 1.0


def test_gate_decision_requires_recall_and_guards() -> None:
    args = argparse.Namespace(
        mrr_regression_tolerance=0.001,
        ndcg_regression_tolerance=0.001,
        overlap_regression_tolerance=0.001,
    )
    baseline = {
        'dense_overlap_at_100': 0.9,
        'map_at_100': 0.5,
        'mrr_at_20': 0.5,
        'ndcg_at_10': 0.5,
        'recall_at_100': 0.5,
    }
    candidate = dict(baseline)
    candidate['recall_at_100'] = 0.51

    decision = gate_decision(
        args=args,
        baseline=baseline,
        candidate=candidate,
    )

    assert decision['status'] == 'smoke_gate_passed'


def test_final_gate_rejects_epoch0_fallback() -> None:
    decision = {
        'checks': {
            'dense_overlap_guard': True,
            'map_non_negative': True,
            'mrr_guard': True,
            'ndcg_guard': True,
            'recall_positive': True,
        },
        'failed_checks': [],
        'status': 'smoke_gate_passed',
    }

    output = final_gate_decision(
        best_epoch=0,
        best_step=0,
        decision=decision,
    )

    assert output['status'] == 'smoke_gate_failed'
    assert output['checks']['trained_checkpoint_selected'] is False
    assert 'trained_checkpoint_selected' in output['failed_checks']


def test_active_locked_bucket_delta_builds_and_serializes() -> None:
    compiler = build_compiler(compiler_args(), dense_dims=16)
    root = torch.randn(2, 16)
    predicted = compiler(root)
    trainable = sum(
        parameter.numel()
        for parameter in compiler.parameters()
        if parameter.requires_grad
    )

    config = serializable_config(argparse.Namespace(
        baseline_checkpoint=Path('/tmp/model.pt'),
        init_checkpoint=Path('/tmp/init.pt'),
        run_name='toy',
    ))

    assert predicted.shape == root.shape
    assert trainable > 5
    assert isinstance(config['baseline_checkpoint'], str)
    assert isinstance(config['init_checkpoint'], str)
