from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'audit_m1701a_scale_adapted_objective.py'
)
SPEC = importlib.util.spec_from_file_location('m1701a_gradient_audit', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_normalized_contrastive_loss_ignores_raw_vector_scale() -> None:
    queries = torch.tensor([[100.0, 0.0]])
    documents = torch.tensor([[[100.0, 0.0], [99.0, 10.0]]])
    ids = [['positive', 'negative']]
    teacher = torch.tensor([[1.0, 0.0]])
    loss = MODULE.normalized_contrastive_loss(
        queries,
        documents,
        ids,
        teacher,
        temperature=0.01,
        false_negative_ratio=0.6,
    )
    assert 0.0 < float(loss) < 1.0


def test_projection_removes_negative_constraint_component() -> None:
    candidate = (torch.tensor([1.0]), torch.tensor([-2.0]))
    reference = (torch.tensor([0.0]), torch.tensor([1.0]))
    projected, applied = MODULE.project_against_constraint(
        candidate,
        reference,
    )
    assert applied
    assert abs(MODULE.gradient_dot(projected, reference)) < 1.0e-6
    assert projected[0].item() == 1.0


def test_projection_keeps_nonconflicting_gradient() -> None:
    candidate = (torch.tensor([1.0]), torch.tensor([2.0]))
    reference = (torch.tensor([0.0]), torch.tensor([1.0]))
    projected, applied = MODULE.project_against_constraint(
        candidate,
        reference,
    )
    assert not applied
    assert torch.equal(projected[0], candidate[0])
    assert torch.equal(projected[1], candidate[1])


def test_audit_gate_requires_an_active_contrastive_term() -> None:
    gate = MODULE.audit_gate(
        term_norms={
            'listwise': 1.0,
            'contrastive': 0.0,
            'document_flops': 0.1,
        },
        entropy_gap=0.01,
        contrastive_loss_value=0.0,
        contrastive_gradient_norm=0.0,
        retrieval_vs_primary_dot=1.0,
        projected_vs_cost_dot=0.0,
        dominance_limit=20.0,
        entropy_gap_limit=0.15,
    )
    assert not gate['pass']
    assert not gate['checks']['contrastive_active']


def test_audit_gate_passes_a_balanced_projected_objective() -> None:
    gate = MODULE.audit_gate(
        term_norms={
            'listwise': 1.0,
            'contrastive': 0.2,
            'document_flops': 0.1,
        },
        entropy_gap=0.05,
        contrastive_loss_value=0.5,
        contrastive_gradient_norm=0.2,
        retrieval_vs_primary_dot=1.0,
        projected_vs_cost_dot=0.0,
        dominance_limit=20.0,
        entropy_gap_limit=0.15,
    )
    assert gate['pass']
