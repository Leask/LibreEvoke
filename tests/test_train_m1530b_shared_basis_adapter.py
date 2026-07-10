from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


SCRIPTS = Path(__file__).parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
BASE = importlib.import_module('train_m1530_retrieval_ursi_head')
MODULE = importlib.import_module('train_m1530b_shared_basis_adapter')


class FakeBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, 3)
        with torch.no_grad():
            self.embedding.weight.copy_(
                torch.arange(48, dtype=torch.float32).view(16, 3) / 48.0
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> SimpleNamespace:
        del attention_mask
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def codebook() -> dict:
    return {
        'fine_centroids': torch.nn.functional.normalize(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0],
                ]
            ),
            dim=1,
        ),
        'mean': torch.zeros(3),
        'background_components': torch.empty(3, 0),
        'background_energy_threshold': 0.0,
        'common_token_ids': [9],
    }


def tokens(input_ids: list[list[int]]) -> dict[str, torch.Tensor]:
    values = torch.tensor(input_ids, dtype=torch.long)
    return {
        'input_ids': values,
        'attention_mask': torch.ones_like(values),
        'special_tokens_mask': torch.zeros_like(values),
    }


def make_basis_model() -> MODULE.SharedBasisConceptModel:
    return MODULE.SharedBasisConceptModel(
        FakeBackbone(),
        codebook(),
        token_k=2,
        query_k=2,
        document_k=3,
        initial_score_scale=2.0,
        adapter_rank=2,
    )


def make_independent_model() -> BASE.RetrievalConceptModel:
    return BASE.RetrievalConceptModel(
        FakeBackbone(),
        codebook(),
        token_k=2,
        query_k=2,
        document_k=3,
        initial_score_scale=2.0,
    )


def test_zero_adapter_matches_independent_initialization() -> None:
    basis = make_basis_model()
    independent = make_independent_model()
    values = tokens([[1, 2]])

    basis_query = basis.encode(values, kind='query')
    basis_document = basis.encode(values, kind='document')
    independent_query = independent.encode(values, kind='query')
    independent_document = independent.encode(values, kind='document')

    assert torch.equal(basis_query, independent_query)
    assert torch.equal(basis_document, independent_document)


def test_gradient_updates_adapter_but_not_centroids_or_backbone() -> None:
    model = make_basis_model()
    query = model.encode(tokens([[1, 2]]), kind='query')
    documents = torch.stack(
        [
            model.encode(tokens([[1, 2]]), kind='document')[0],
            model.encode(tokens([[3, 4]]), kind='document')[0],
        ]
    ).unsqueeze(0)
    loss = BASE.teacher_kl(
        model.score(query, documents),
        torch.tensor([[3.0, 1.0]]),
    )
    loss.backward()

    assert model.adapter_up.weight.grad is not None
    assert torch.count_nonzero(model.adapter_up.weight.grad) > 0
    assert all(
        parameter.grad is None for parameter in model.projection.parameters()
    )
    assert all(
        parameter.grad is None for parameter in model.backbone.parameters()
    )


def test_rank_two_parameter_count_is_bounded() -> None:
    model = make_basis_model()
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert trainable == 2 * 3 * 2 + 1


def test_identity_check_enforces_tolerance() -> None:
    reference = {'kl': 1.0, 'active_concepts': 10, 'valid': True}
    matching = {'kl': 1.0 + 5.0e-7, 'active_concepts': 10, 'valid': True}
    changed = {'kl': 1.0 + 2.0e-6, 'active_concepts': 10, 'valid': True}

    assert MODULE.identity_check(matching, reference)['passed'] is True
    assert MODULE.identity_check(changed, reference)['passed'] is False


def test_frontier_dominance_requires_all_metrics() -> None:
    frontier = [
        {
            'kl': 1.44,
            'teacher_top1_agreement': 0.50,
            'teacher_pair_order_agreement': 0.84,
        }
    ]
    dominating = {
        'kl': 1.43,
        'teacher_top1_agreement': 0.50,
        'teacher_pair_order_agreement': 0.84,
    }
    tradeoff = {
        'kl': 1.43,
        'teacher_top1_agreement': 0.49,
        'teacher_pair_order_agreement': 0.85,
    }

    assert MODULE.dominates_frontier(dominating, frontier) is True
    assert MODULE.dominates_frontier(tradeoff, frontier) is False


def test_hard_soft_loss_preserves_soft_default() -> None:
    student = torch.tensor([[0.4, 0.3, 0.2]], requires_grad=True)
    teacher = torch.tensor([[0.0, 3.0, 1.0]])

    soft_only, soft_metrics = MODULE.distillation_loss(
        student,
        teacher,
        0.0,
    )
    hard_soft, hard_metrics = MODULE.distillation_loss(
        student,
        teacher,
        1.0,
    )

    assert torch.equal(soft_only, BASE.teacher_kl(student, teacher))
    assert hard_soft > soft_only
    assert soft_metrics['soft_kl'] == hard_metrics['soft_kl']
    assert hard_metrics['hard_top1_ce'] > 0.0
