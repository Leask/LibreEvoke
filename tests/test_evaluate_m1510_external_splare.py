from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluate_m1510_external_splare import (
    build_posting_index,
    canonical_doc_id,
    gate_analysis,
    query_metrics,
    rank_query,
    repair_and_count_jsonl,
)


def test_canonical_doc_id_preserves_canonical_value() -> None:
    canonical = 'beir15:scifact:d:123'
    assert canonical_doc_id('scifact', canonical) == canonical
    assert canonical_doc_id('scifact', '123') == canonical


def test_posting_index_scores_only_touched_documents(tmp_path: Path) -> None:
    path = tmp_path / 'documents.jsonl'
    rows = [
        {'id': 'd1', 'dimensions': [1, 2], 'weights': [1.0, 2.0]},
        {'id': 'd2', 'dimensions': [1], 'weights': [4.0]},
        {'id': 'd3', 'dimensions': [3], 'weights': [9.0]},
    ]
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    index = build_posting_index(path)
    ranking, costs, touched = rank_query(index, [1, 2], [1.0, 1.0], 1000)
    assert ranking == ['d2', 'd1']
    assert costs == {'touched_postings': 3, 'touched_docs': 2}
    assert touched == {'d1', 'd2'}


def test_query_metrics_match_expected_cutoffs() -> None:
    qrel = {'d1': 1.0, 'd3': 1.0}
    metrics = query_metrics(['d2', 'd1'], {'d1', 'd2', 'd3'}, qrel, 1000)
    assert metrics['recall_at_100'] == pytest.approx(0.5)
    assert metrics['map_at_100'] == pytest.approx(0.25)
    assert metrics['mrr_at_20'] == pytest.approx(0.5)
    assert metrics['candidate_upper_bound'] == pytest.approx(0.5)
    assert metrics['candidate_upper_bound_all_touched'] == pytest.approx(1.0)


def test_repair_jsonl_truncates_interrupted_tail(tmp_path: Path) -> None:
    path = tmp_path / 'partial.jsonl'
    valid = {'id': 'd1', 'dimensions': [1], 'weights': [2.0]}
    path.write_bytes((json.dumps(valid) + '\n{"id":').encode())
    assert repair_and_count_jsonl(path) == 1
    assert path.read_text(encoding='utf-8') == json.dumps(valid) + '\n'


def test_gate_rejects_quality_win_that_touches_full_corpus() -> None:
    quality = {
        'ndcg_at_10': 0.4,
        'map_at_100': 0.3,
        'recall_at_100': 0.5,
        'mrr_at_20': 0.6,
    }
    rows = [
        {
            'dataset': dataset,
            'source': 'SPLARE-independent-reproduction',
            'summary': {**quality, 'touched_docs_mean': 100.0},
            'index': {'doc_count': 100, 'max_df_ratio': 1.0},
        }
        for dataset in ('a', 'b')
    ]
    for dataset in ('a', 'b'):
        for source in ('dense', 'P1-a0125'):
            rows.append(
                {
                    'dataset': dataset,
                    'source': source,
                    'summary': {
                        metric: value - 0.1
                        for metric, value in quality.items()
                    },
                }
            )
    gate = gate_analysis(rows)
    assert gate['dataset_passes'] == 0
    assert gate['cost_failure_datasets'] == 2
    assert gate['decision'] == 'stop_pooled_branch_consider_grouped_posting'
