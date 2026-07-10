from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from train_m1518_splare_df_flops import (  # noqa: E402
    TrainingConfig,
    compute_student_scores,
    forward_training_batch,
    kl_distillation_loss,
    pair_accuracy,
    score_cosine,
    top_k_prune,
    touched_document_ratio,
)


class FakeTokenizer:
    def __call__(self, texts: list[str], **_: object) -> dict[str, torch.Tensor]:
        values = [1 + (sum(text.encode()) % 3) for text in texts]
        input_ids = torch.tensor(values).view(-1, 1)
        return {
            'input_ids': input_ids,
            'attention_mask': torch.ones_like(input_ids),
        }


class FakeSparseModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del attention_mask
        values = input_ids.float() * self.scale
        return torch.cat((values, values * 2.0, values * 0.5), dim=-1)


def training_config(mode: str) -> TrainingConfig:
    return TrainingConfig(
        mode=mode,
        seed=1518,
        max_steps=1,
        batch_size=1,
        grad_accum=1,
        learning_rate=1e-3,
        max_length=8,
        n_negs=2,
        temperature=1.0,
        lambda_q=0.1,
        lambda_d=0.1,
        df_loss_scale=1.0,
        eval_every=1,
        eval_samples=1,
        eval_batch_size=1,
        query_k=2,
        document_k=2,
        alpha=0.10,
        beta=10.0,
    )


def test_student_score_layout_is_positive_then_negatives() -> None:
    query = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    documents = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [2.0, 0.0],
        ]
    )

    scores = compute_student_scores(query, documents, 2, 2)

    assert scores.tolist() == [[1.0, 2.0, 3.0], [4.0, 3.0, 6.0]]


def test_top_k_prune_retains_values_and_positions() -> None:
    values = torch.tensor([[1.0, 4.0, 2.0, 3.0]])

    pruned = top_k_prune(values, 2)

    assert pruned.tolist() == [[0.0, 4.0, 0.0, 3.0]]


def test_touch_ratio_uses_posting_union() -> None:
    mean, p95 = touched_document_ratio(
        [[1], [2], [1, 2]],
        [[1], [2], [1, 2], [3]],
    )

    assert mean == pytest.approx((0.5 + 0.5 + 0.75) / 3.0)
    assert 0.5 <= p95 <= 0.75


def test_pair_accuracy_and_score_cosine() -> None:
    scores = torch.tensor([[3.0, 2.0, 1.0], [0.0, 1.0, -1.0]])

    assert pair_accuracy(scores) == pytest.approx(0.75)
    assert score_cosine(scores, scores) == pytest.approx(1.0)


def test_kl_is_zero_for_identical_temperature_one_scores() -> None:
    scores = torch.tensor([[3.0, 2.0, 1.0]])

    assert kl_distillation_loss(scores, scores, 1.0).item() == pytest.approx(
        0.0,
        abs=1e-7,
    )


def test_df_branch_changes_only_document_regularizer() -> None:
    model = FakeSparseModel()
    tokenizer = FakeTokenizer()
    batch = [
        {
            'query': 'q',
            'pos': 'p',
            'pos_score': 3.0,
            'negs': ['n1', 'n2'],
            'neg_scores': [2.0, 1.0],
        }
    ]
    baseline, baseline_diagnostics = forward_training_batch(
        model,
        tokenizer,
        batch,
        config=training_config('flops'),
        device=torch.device('cpu'),
        df_ratio=None,
    )
    conditioned, conditioned_diagnostics = forward_training_batch(
        model,
        tokenizer,
        batch,
        config=training_config('df-flops'),
        device=torch.device('cpu'),
        df_ratio=torch.tensor([1.0, 0.05, 0.01]),
    )

    assert conditioned_diagnostics['kl'] == pytest.approx(
        baseline_diagnostics['kl']
    )
    assert conditioned_diagnostics['flops_q'] == pytest.approx(
        baseline_diagnostics['flops_q']
    )
    assert conditioned_diagnostics['flops_d'] < baseline_diagnostics['flops_d']
    conditioned.backward()
    assert model.scale.grad is not None
    assert torch.isfinite(model.scale.grad)
    assert conditioned.item() != pytest.approx(baseline.item())


def test_df_budget_scale_is_inactive_before_df_refresh() -> None:
    model = FakeSparseModel()
    tokenizer = FakeTokenizer()
    batch = [
        {
            'query': 'q',
            'pos': 'p',
            'pos_score': 3.0,
            'negs': ['n1', 'n2'],
            'neg_scores': [2.0, 1.0],
        }
    ]
    baseline, baseline_diagnostics = forward_training_batch(
        model,
        tokenizer,
        batch,
        config=training_config('flops'),
        device=torch.device('cpu'),
        df_ratio=None,
    )
    corrected_config = replace(
        training_config('df-flops'),
        df_loss_scale=2.5,
    )
    corrected, corrected_diagnostics = forward_training_batch(
        model,
        tokenizer,
        batch,
        config=corrected_config,
        device=torch.device('cpu'),
        df_ratio=None,
    )

    assert corrected.item() == pytest.approx(baseline.item())
    assert corrected_diagnostics == baseline_diagnostics
    assert corrected_diagnostics['df_loss_scale_active'] == 1.0


def test_df_budget_scale_applies_after_df_refresh() -> None:
    model = FakeSparseModel()
    tokenizer = FakeTokenizer()
    batch = [
        {
            'query': 'q',
            'pos': 'p',
            'pos_score': 3.0,
            'negs': ['n1', 'n2'],
            'neg_scores': [2.0, 1.0],
        }
    ]
    config = replace(training_config('df-flops'), df_loss_scale=2.5)
    _, diagnostics = forward_training_batch(
        model,
        tokenizer,
        batch,
        config=config,
        device=torch.device('cpu'),
        df_ratio=torch.tensor([1.0, 0.05, 0.01]),
    )

    assert diagnostics['df_loss_scale_active'] == 2.5
    assert diagnostics['flops_d_scaled'] == pytest.approx(
        diagnostics['flops_d'] * 2.5
    )
