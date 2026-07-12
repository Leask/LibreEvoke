from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts'
    / 'materialize_m1701_cross_teacher.py'
)
SPEC = importlib.util.spec_from_file_location('m1701_cross_teacher', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(SCRIPT.parent))
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_normalize_teacher_scores_clips_global_percentiles() -> None:
    scores = np.arange(200, dtype=np.float32).reshape(20, 10)
    normalized, metadata = MODULE.normalize_teacher_scores(scores)
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0
    assert metadata['p01'] > 0.0
    assert metadata['p99'] < 199.0


def test_ranking_summary_counts_positive_first() -> None:
    scores = np.asarray(
        [
            [3.0, 2.0, 1.0],
            [1.0, 2.0, 0.0],
        ],
        dtype=np.float32,
    )
    summary = MODULE.ranking_summary(scores)
    assert summary['positive_top1'] == 0.5
    assert summary['positive_mrr'] == 0.75
    assert summary['pairwise_accuracy'] == 0.75


def test_teacher_gate_requires_absolute_and_root_relative_quality() -> None:
    root = {
        'positive_top1': 0.74,
        'pairwise_accuracy': 0.93,
    }
    teacher = {
        'positive_top1': 0.88,
        'pairwise_accuracy': 0.97,
        'row_score_std_p50': 0.2,
    }
    assert MODULE.teacher_gate(teacher, root)['pass']
    teacher['positive_top1'] = 0.77
    assert not MODULE.teacher_gate(teacher, root)['pass']


def test_candidate_helpers_keep_positive_at_zero() -> None:
    row = {
        'positive_doc_id': 'p',
        'positive_text': 'positive',
        'negative_doc_ids': ['n1', 'n2'],
        'negative_texts': ['negative one', 'negative two'],
    }
    assert MODULE.candidate_ids(row) == ['p', 'n1', 'n2']
    assert MODULE.candidate_texts(row) == [
        'positive',
        'negative one',
        'negative two',
    ]


def test_load_rows_accepts_current_pyarrow_columns_contract(
    tmp_path: Path,
) -> None:
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    path = tmp_path / 'rows.parquet'
    parquet.write_table(
        arrow.Table.from_pylist(
            [
                {
                    'query_id': 'q1',
                    'query': 'query',
                    'positive_doc_id': 'p1',
                    'positive_text': 'positive',
                    'negative_doc_ids': [f'n{i}' for i in range(15)],
                    'negative_texts': [
                        f'negative {i}' for i in range(15)
                    ],
                    'subset': 'msmarco_passage',
                }
            ]
        ),
        path,
    )
    rows = MODULE.load_rows(path, count=1, negatives=15)
    assert rows[0]['query_id'] == 'q1'
