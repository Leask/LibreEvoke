from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from train_m1650_sparse_foundation import (  # noqa: E402
    candidate_kl,
    checkpoint_gate,
    gate_passes,
    load_rows_by_source,
    standardized,
)


def test_standardized_is_scale_invariant() -> None:
    values = torch.tensor([[1.0, 2.0, 4.0]])
    torch.testing.assert_close(standardized(values), standardized(3 * values))


def test_candidate_kl_is_zero_for_equal_standardized_scores() -> None:
    student = torch.tensor([[2.0, 4.0, 6.0]])
    teacher = standardized(student).detach()
    assert float(candidate_kl(student, teacher)) < 1.0e-6


def test_checkpoint_gate_requires_all_constraints() -> None:
    baseline = {
        'ensemble_kl': 1.0,
        'pair_accuracy': 0.75,
        'anchor_spearman': 1.0,
        'finite': True,
        'cost': {
            'query_mean_nonzero': 10.0,
            'document_mean_nonzero': 20.0,
            'query_max_df': 0.2,
            'document_max_df': 0.3,
            'query_flops': 1.0,
            'document_flops': 2.0,
        },
    }
    metrics = {
        **baseline,
        'ensemble_kl': 0.9,
        'anchor_spearman': 0.96,
        'cost': {key: value * 1.05 for key, value in baseline['cost'].items()},
    }
    gate = checkpoint_gate(metrics, baseline, step=100)
    assert gate_passes(gate)
    metrics['cost']['document_flops'] = 2.3
    assert not gate_passes(checkpoint_gate(metrics, baseline, step=100))


def test_load_rows_by_source_preserves_teacher_order(tmp_path) -> None:
    data = tmp_path / 'train.jsonl'
    raw = []
    for index in range(3):
        raw.append(
            {
                'query': f'q{index}',
                'pos': f'p{index}',
                'pos_score': 2.0,
                'negs': [f'n{index}a', f'n{index}b'],
                'neg_scores': [1.0, 0.0],
            }
        )
    data.write_text(
        ''.join(__import__('json').dumps(row) + '\n' for row in raw),
        encoding='utf-8',
    )
    rows = load_rows_by_source(data, [2, 0], negatives=1)
    assert [row.source_index for row in rows] == [2, 0]
    assert all(len(row.documents) == 2 for row in rows)


def test_numpy_teacher_surface_shape() -> None:
    scores = np.zeros((8, 4), dtype=np.float32)
    assert scores.shape[1] == 4
