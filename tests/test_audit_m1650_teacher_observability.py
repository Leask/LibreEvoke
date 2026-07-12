from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from audit_m1650_teacher_observability import (  # noqa: E402
    load_sample,
    pair_accuracy,
    score_summary,
    teacher_gate,
    top1_accuracy,
    zscore_rows,
)


def test_zscore_rows_handles_constant_teacher() -> None:
    values = np.asarray([[1.0, 1.0], [1.0, 3.0]])
    output = zscore_rows(values)
    np.testing.assert_allclose(output[0], 0.0)
    np.testing.assert_allclose(output[1], [-1.0, 1.0])


def test_accuracy_uses_first_candidate_as_positive() -> None:
    scores = np.asarray([[3.0, 2.0, 1.0], [1.0, 2.0, 1.0]])
    assert top1_accuracy(scores) == 0.5
    assert pair_accuracy(scores) == 0.625


def test_teacher_gate_accepts_ensemble_improvement() -> None:
    dense = np.asarray([[3.0, 0.0], [3.0, 0.0]])
    sparse = np.asarray([[0.0, 3.0], [3.0, 0.0]])
    cross = dense.copy()
    summary = score_summary(dense, sparse, cross)
    gate = teacher_gate(summary)
    assert summary['ensemble']['top1_accuracy'] == 1.0
    assert gate['authorize_training'] is True


def test_teacher_gate_rejects_no_complementarity() -> None:
    dense = np.asarray([[0.0, 3.0], [3.0, 0.0]])
    sparse = dense.copy()
    summary = score_summary(dense, sparse, dense)
    gate = teacher_gate(summary)
    assert gate['authorize_training'] is False


def test_load_sample_is_deterministic(tmp_path) -> None:
    path = tmp_path / 'train.jsonl'
    rows = []
    for index in range(8):
        rows.append(
            {
                'query': f'q{index}',
                'pos': f'p{index}',
                'pos_score': 2.0,
                'negs': [f'n{index}a', f'n{index}b'],
                'neg_scores': [1.0, 0.0],
            }
        )
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    first = load_sample(path, rows=4, negatives=1, seed=7)
    second = load_sample(path, rows=4, negatives=1, seed=7)
    assert [row.source_index for row in first] == [
        row.source_index for row in second
    ]
    assert all(len(row.documents) == 2 for row in first)
