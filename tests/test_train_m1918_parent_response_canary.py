from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scripts.train_m1918_parent_response_canary as train


class FakeTokenizer:
    all_special_ids = [0]

    def __call__(self, texts: list[str], **_: object) -> dict[str, torch.Tensor]:
        rows = len(texts)
        return {
            'input_ids': torch.ones((rows, 2), dtype=torch.long),
            'attention_mask': torch.ones((rows, 2), dtype=torch.long),
        }


class FakeMaskedLm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits = torch.nn.Parameter(torch.ones((1, 2, 4)))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> SimpleNamespace:
        del attention_mask
        return SimpleNamespace(logits=self.logits.expand(len(input_ids), -1, -1))


def candidate(key: str, label: str, parent: float, pplx: float) -> dict[str, object]:
    return {
        'key': key,
        'label': label,
        'title': '',
        'text': key,
        'scores': {'opensearch': parent, 'm1914': parent, 'pplx': pplx},
    }


def teacher_row() -> dict[str, object]:
    return {
        'query_id': 'q1',
        'query_hash': 'h1',
        'query': 'query',
        'subset': 'nq',
        'candidates': [
            candidate('p', 'positive', 2.0, 2.5),
            candidate('n1', 'negative', 1.9, 0.1),
            candidate('n2', 'negative', 0.1, 2.4),
            candidate('u1', 'unjudged', 1.5, 1.6),
            candidate('u2', 'unjudged', 1.4, 1.7),
            candidate('n3', 'negative', 1.3, 1.2),
            candidate('n4', 'negative', 1.2, 1.3),
            candidate('n5', 'negative', 1.1, 1.1),
            candidate('n6', 'negative', 1.0, 1.0),
        ],
    }


def test_select_candidates_preserves_positive_and_hard_negatives() -> None:
    selected = train.select_candidates(
        teacher_row(),
        parent='opensearch',
        candidate_count=8,
    )
    assert selected['labels'][0] == 1
    assert selected['labels'].count(0) >= 2
    assert len(set(item['key'] for item in selected['candidates'])) == 8


def test_load_rows(tmp_path: Path) -> None:
    path = tmp_path / 'teacher.jsonl'
    path.write_text(json.dumps(teacher_row()) + '\n', encoding='utf-8')
    rows = train.load_rows(path, parent='m1914', candidate_count=8)
    assert len(rows) == 1
    assert len(rows[0]['pplx_scores']) == 8


def test_balanced_order_cycles_subsets() -> None:
    rows = [
        {'subset': subset}
        for subset in ('fever', 'hotpotqa', 'nq')
        for _ in range(2)
    ]
    schedule = train.balanced_training_order(
        rows,
        steps=3,
        batch_size=1,
        seed=1,
    )
    assert [rows[item[0]]['subset'] for item in schedule] == [
        'fever',
        'hotpotqa',
        'nq',
    ]


def test_candidate_kl_is_zero_for_identical_scores() -> None:
    scores = torch.tensor([[1.0, 2.0, 3.0]])
    assert train.candidate_kl(scores, scores).item() == pytest.approx(0.0)


def test_opensearch_special_mask_preserves_backward_graph() -> None:
    model = FakeMaskedLm()
    impacts = train.pooled_impacts(
        model,
        FakeTokenizer(),
        ['document'],
        parent='opensearch',
        side='document',
        device=torch.device('cpu'),
    )
    assert impacts[0, 0].item() == 0.0
    impacts.sum().backward()
    assert model.logits.grad is not None


def test_label_metrics() -> None:
    scores = np.asarray([[3.0, 2.0, 1.0]], dtype=np.float32)
    labels = np.asarray([[1, 0, 0]], dtype=np.int64)
    assert train.label_metrics(scores, labels) == {
        'positive_top1': 1.0,
        'positive_mrr': 1.0,
        'pairwise_accuracy': 1.0,
    }


def test_checkpoint_gate_requires_joint_gain() -> None:
    baseline = {
        'pplx_kl': 1.0,
        'label': {'pairwise_accuracy': 0.8, 'positive_top1': 0.7},
        'parent_positive_top1_retention': 1.0,
        'support_cosine': 1.0,
        'cost': {'documents': {'mean_nonzero': 100.0, 'max_df_ratio': 0.3}},
        'subsets': {
            'nq': {'pairwise_accuracy': 0.8},
        },
        'finite': True,
    }
    improved = json.loads(json.dumps(baseline))
    improved['pplx_kl'] = 0.9
    improved['label']['pairwise_accuracy'] = 0.81
    gate = train.checkpoint_gate(improved, baseline, step=25)
    assert train.gate_passes(gate)
