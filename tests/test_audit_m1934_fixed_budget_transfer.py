from __future__ import annotations

import numpy as np
from scipy import sparse

from scripts.audit_m1930b_one_index_additive_closure import evaluate_scores
from scripts.audit_m1934_fixed_budget_transfer import (
    assess_transfer,
    streaming_product_metrics,
)


METRICS = {
    'candidate_upper_bound': 0.8,
    'map_at_100': 0.3,
    'mrr_at_20': 0.4,
    'ndcg_at_10': 0.35,
    'recall_at_100': 0.6,
}


def make_result(
    datasets: tuple[str, ...],
    *,
    metric_delta: dict[str, float] | None = None,
    ratio: float = 1.0,
) -> dict[str, object]:
    deltas = metric_delta or {}
    metrics = {
        key: value + deltas.get(key, 0.0)
        for key, value in METRICS.items()
    }
    return {
        'datasets': {
            dataset: {
                'lexical_postings': 100,
                'metrics': dict(metrics),
                'semantic_budget_target_postings': round(100 * ratio),
                'semantic_stats': {'postings': round(100 * ratio)},
                'semantic_to_lexical_posting_ratio': ratio,
            }
            for dataset in datasets
        },
        'macro': dict(metrics),
    }


def test_safe_single_canary_continues_without_promoting() -> None:
    datasets = ('scidocs',)
    baseline = make_result(datasets)
    candidate = make_result(
        datasets,
        metric_delta={'recall_at_100': 0.003},
        ratio=1.125,
    )
    assessment, _ = assess_transfer(
        baseline=baseline,
        candidate=candidate,
        datasets=datasets,
        minimum_datasets=3,
        candidate_budget_ratio=1.125,
    )
    assert assessment.decision == 'continue_fixed_budget_transfer'


def test_three_row_macro_gain_authorizes_native_canary() -> None:
    datasets = ('scidocs', 'quora', 'trec-covid')
    baseline = make_result(datasets)
    candidate = make_result(
        datasets,
        metric_delta={'candidate_upper_bound': 0.003},
        ratio=1.125,
    )
    assessment, _ = assess_transfer(
        baseline=baseline,
        candidate=candidate,
        datasets=datasets,
        minimum_datasets=3,
        candidate_budget_ratio=1.125,
    )
    assert assessment.decision == 'authorize_native_unseen_canary'


def test_material_row_harm_stops_transfer() -> None:
    datasets = ('scidocs',)
    baseline = make_result(datasets)
    candidate = make_result(
        datasets,
        metric_delta={'ndcg_at_10': -0.02},
        ratio=1.125,
    )
    assessment, _ = assess_transfer(
        baseline=baseline,
        candidate=candidate,
        datasets=datasets,
        minimum_datasets=3,
        candidate_budget_ratio=1.125,
    )
    assert assessment.decision == 'stop_fixed_budget_transfer'


def test_rounded_posting_target_is_not_rejected_by_float_ratio() -> None:
    datasets = ('scidocs',)
    baseline = make_result(datasets)
    candidate = make_result(
        datasets,
        metric_delta={'candidate_upper_bound': 0.003},
        ratio=1.125000046,
    )
    candidate['datasets']['scidocs'].update({
        'lexical_postings': 2_668_575,
        'semantic_budget_target_postings': 3_002_147,
        'semantic_stats': {'postings': 3_002_147},
    })
    assessment, _ = assess_transfer(
        baseline=baseline,
        candidate=candidate,
        datasets=datasets,
        minimum_datasets=3,
        candidate_budget_ratio=1.125,
    )
    assert assessment.decision == 'continue_fixed_budget_transfer'


def test_streaming_metrics_match_materialized_scores() -> None:
    queries = sparse.csr_matrix(
        np.asarray(
            [
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.0],
                [0.5, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    documents = sparse.csr_matrix(
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.5, 0.0, 0.5],
            ],
            dtype=np.float32,
        )
    )
    query_ids = ('q0', 'q1', 'q2')
    document_ids = ('d0', 'd1', 'd2', 'd3')
    qrels = {
        'q0': {'d0': 1.0},
        'q1': {'d1': 1.0},
        'q2': {'d2': 1.0},
    }
    materialized, _ = evaluate_scores(
        queries @ documents.T,
        query_ids=query_ids,
        document_ids=document_ids,
        qrels=qrels,
        candidate_k=3,
    )
    streamed = streaming_product_metrics(
        queries=queries,
        documents=documents,
        query_ids=query_ids,
        document_ids=document_ids,
        qrels=qrels,
        candidate_k=3,
        query_batch_size=2,
    )

    assert set(streamed) == set(materialized)
    for key, value in materialized.items():
        assert streamed[key] == value
