import json
from pathlib import Path

from scripts.audit_m606_p1_dense_surface import SurfaceInput
from scripts.audit_m606_p1_dense_surface import evaluate_surface
from scripts.audit_m606_p1_dense_surface import pairwise_dense_order_agreement
from scripts.audit_m606_p1_dense_surface import parse_surface_spec
from scripts.audit_m606_p1_dense_surface import query_dense_surface_metrics


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def test_parse_surface_spec_reads_dataset_and_paths() -> None:
    surface = parse_surface_spec('toy=audit.jsonl:dense.jsonl')

    assert surface == SurfaceInput(
        dataset='toy',
        audit_jsonl=Path('audit.jsonl'),
        dense_ranking_jsonl=Path('dense.jsonl'),
    )


def test_pairwise_dense_order_agreement_counts_inversions() -> None:
    agreed, total = pairwise_dense_order_agreement(
        ['d1', 'd2', 'd3'],
        {'d1': 1, 'd2': 3, 'd3': 2},
        limit=100,
    )

    assert agreed == 2
    assert total == 3


def test_query_dense_surface_metrics_separates_coverage_and_order() -> None:
    rows = [
        {
            'query_id': 'q1',
            'doc_id': 'd1',
            'candidate_present': True,
            'p1_rank': 2,
            'p1_score': 0.8,
            'p1_zscore': 1.0,
            'label': 1,
        },
        {
            'query_id': 'q1',
            'doc_id': 'd2',
            'candidate_present': True,
            'p1_rank': 4,
            'p1_score': 0.6,
            'p1_zscore': 0.5,
            'label': 0,
        },
        {
            'query_id': 'q1',
            'doc_id': 'd4',
            'candidate_present': True,
            'p1_rank': 1,
            'p1_score': 1.0,
            'p1_zscore': 2.0,
            'label': 0,
        },
    ]

    metrics = query_dense_surface_metrics(
        dataset='toy',
        query_id='q1',
        rows=rows,
        dense_docs=['d1', 'd2', 'd3'],
        top_k=3,
        candidate_k=10,
        pairwise_doc_limit=100,
    )

    assert metrics['dense_topk_candidate_coverage'] == 2 / 3
    assert metrics['dense_topk_p1_candidate_coverage'] == 2 / 3
    assert metrics['dense_topk_p1_topk_recall'] == 1 / 3
    assert metrics['p1_topk_dense_precision'] == 1 / 2
    assert metrics['dense_pairwise_order_agreement'] == 1.0
    assert metrics['dense_docs_missing_p1_candidate'] == 1
    assert metrics['qrels_positive_negative_zscore_margin'] == -0.25
    assert metrics['examples']['missing_dense_docs'] == ['d3']
    assert metrics['examples']['p1_topk_not_dense_docs'] == ['d4']


def test_evaluate_surface_uses_common_queries_only(tmp_path: Path) -> None:
    audit_path = tmp_path / 'audit.jsonl'
    dense_path = tmp_path / 'dense.jsonl'
    write_jsonl(
        audit_path,
        [
            {
                'query_id': 'q1',
                'doc_id': 'd1',
                'candidate_present': True,
                'p1_rank': 1,
                'p1_score': 1.0,
                'p1_zscore': 1.0,
                'label': 0,
            },
            {
                'query_id': 'q2',
                'doc_id': 'd2',
                'candidate_present': True,
                'p1_rank': 1,
                'p1_score': 1.0,
                'p1_zscore': 1.0,
                'label': 0,
            },
        ],
    )
    write_jsonl(
        dense_path,
        [
            {'query_id': 'q1', 'doc_ids': ['d1']},
            {'query_id': 'q3', 'doc_ids': ['d3']},
        ],
    )

    query_rows, summary = evaluate_surface(
        SurfaceInput('toy', audit_path, dense_path),
        top_k=1,
        candidate_k=10,
        pairwise_doc_limit=100,
    )

    assert len(query_rows) == 1
    assert query_rows[0]['query_id'] == 'q1'
    assert summary['common_query_count'] == 1
    assert summary['missing_dense_query_count'] == 1
    assert summary['missing_audit_query_count'] == 1
