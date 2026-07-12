from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1701_objective_gradients.py'
)
SPEC = importlib.util.spec_from_file_location('m1701_gradient_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_listwise_kl_is_zero_for_matching_distributions() -> None:
    queries = torch.tensor([[1.0, 0.0]])
    documents = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    teacher = torch.tensor([[6.0, 0.0]])
    loss = MODULE.listwise_kl(
        queries,
        documents,
        teacher,
        student_temperature=0.05,
        teacher_temperature=0.3,
    )
    assert abs(float(loss)) < 1.0e-6


def test_contrastive_loss_rewards_a_stronger_positive() -> None:
    documents = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    ids = [['positive', 'negative']]
    teacher = torch.tensor([[1.0, 0.0]])
    good = MODULE.contrastive_loss(
        torch.tensor([[1.0, 0.0]]),
        documents,
        ids,
        teacher,
        temperature=1.0,
        false_negative_ratio=0.6,
    )
    bad = MODULE.contrastive_loss(
        torch.tensor([[0.0, 1.0]]),
        documents,
        ids,
        teacher,
        temperature=1.0,
        false_negative_ratio=0.6,
    )
    assert good < bad


def test_combined_cosine_uses_query_and_document_gradients() -> None:
    left = (torch.tensor([1.0]), torch.tensor([1.0]))
    right = (torch.tensor([1.0]), torch.tensor([-1.0]))
    assert MODULE.combined_cosine(left, right) == 0.0


def test_score_scale_summary_matches_row_standard_deviations() -> None:
    student = torch.tensor([[0.0, 2.0], [0.0, 2.0]])
    teacher = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    summary = MODULE.score_scale_summary(
        student,
        teacher,
        student_temperature=0.05,
        teacher_temperature=0.3,
    )
    assert abs(summary['entropy_matched_student_temperature'] - 0.6) < 1e-6
    assert abs(
        summary['student_entropy_matched'] - summary['teacher_entropy']
    ) < 1e-6


def test_objective_gate_requires_projection_for_conflict() -> None:
    gate = MODULE.objective_gate(
        {'listwise': 1.0, 'contrastive': 0.5, 'cost': 0.2},
        {'listwise_vs_contrastive': 0.5, 'listwise_vs_cost': -0.1},
        dominance_limit=20.0,
    )
    assert gate['pass']
    assert gate['requires_projection']


def test_objective_gate_requires_projection_for_dominance() -> None:
    gate = MODULE.objective_gate(
        {'listwise': 21.0, 'contrastive': 1.0, 'cost': 2.0},
        {'listwise_vs_contrastive': 0.5, 'listwise_vs_cost': 0.1},
        dominance_limit=20.0,
    )
    assert gate['dominance_ratio'] == 21.0
    assert gate['requires_projection']
