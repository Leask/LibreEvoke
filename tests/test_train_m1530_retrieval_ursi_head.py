from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'train_m1530_retrieval_ursi_head.py'
SPEC = importlib.util.spec_from_file_location('m1530_head', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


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


def make_model() -> MODULE.RetrievalConceptModel:
    return MODULE.RetrievalConceptModel(
        FakeBackbone(),
        codebook(),
        token_k=2,
        query_k=2,
        document_k=3,
        initial_score_scale=2.0,
    )


def test_shared_head_respects_budget_and_background() -> None:
    model = make_model()

    query = model.encode(tokens([[1, 2]]), kind='query')
    document = model.encode(tokens([[1, 2]]), kind='document')
    background = model.encode(tokens([[9]]), kind='document')

    assert query.shape == (1, 4)
    assert document.shape == (1, 4)
    assert int((query > 0).sum()) <= 2
    assert int((document > 0).sum()) <= 3
    assert torch.all(query >= 0)
    assert torch.all(document >= 0)
    assert torch.equal(background, torch.zeros_like(background))


def test_backbone_is_frozen_and_teacher_kl_updates_head() -> None:
    model = make_model()
    query = model.encode(tokens([[1, 2]]), kind='query')
    documents = torch.stack(
        [
            model.encode(tokens([[1, 2]]), kind='document')[0],
            model.encode(tokens([[3, 4]]), kind='document')[0],
        ]
    ).unsqueeze(0)
    student = model.score(query, documents)
    teacher = torch.tensor([[3.0, 1.0]])

    loss = MODULE.teacher_kl(student, teacher)
    loss.backward()

    assert model.projection.weight.grad is not None
    assert all(
        parameter.grad is None for parameter in model.backbone.parameters()
    )


def test_teacher_dataset_applies_limit_and_negative_count(
    tmp_path: Path,
) -> None:
    path = tmp_path / 'teacher.jsonl'
    rows = [
        {
            'query': f'q{index}',
            'pos': f'p{index}',
            'pos_score': 5.0,
            'negs': ['n1', 'n2'],
            'neg_scores': [2.0, 1.0],
        }
        for index in range(3)
    ]
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    dataset = MODULE.TeacherDataset(path, n_negs=2, limit=2)

    assert len(dataset) == 2
    assert dataset[0]['documents'] == ['p0', 'n1', 'n2']
    assert dataset[0]['teacher_scores'] == [5.0, 2.0, 1.0]


def test_promotion_gate_rejects_scale_only_kl_gain() -> None:
    initial = {
        'kl': 1.0,
        'teacher_top1_agreement': 0.40,
        'teacher_pair_order_agreement': 0.60,
        'touch_mean': 0.20,
        'max_df_ratio': 0.30,
        'active_concepts': 100,
        'impacts_finite': True,
        'impacts_non_negative': True,
        'scores_finite': True,
    }
    scale_only = {
        **initial,
        'kl': 0.80,
    }
    aligned = {
        **scale_only,
        'teacher_top1_agreement': 0.46,
    }

    assert MODULE.promotion_gate(scale_only, initial)[
        'ordering_improvement'
    ] is False
    assert all(MODULE.promotion_gate(aligned, initial).values())


def test_exact_touch_uses_posting_union() -> None:
    mean, p95 = MODULE.exact_touch(
        [[1], [2]],
        [[1], [1, 2], [3]],
    )

    assert mean == 0.5
    assert 0.63 < p95 < 0.66
