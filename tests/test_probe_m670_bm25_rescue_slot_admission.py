from scripts.probe_m670_bm25_rescue_slot_admission import evaluate_variant
from scripts.probe_m670_bm25_rescue_slot_admission import guard_variant
from scripts.probe_m670_bm25_rescue_slot_admission import (
    rerank_with_slot_admission,
)


def test_slot_admission_preserves_head_and_promotes_bm25_tail() -> None:
    rows = [
        {
            'candidate_present': True,
            'doc_id': 'head',
            'fused_rank': 1,
            'bm25_rank': 100,
        },
        {
            'candidate_present': True,
            'doc_id': 'tail-weak',
            'fused_rank': 2,
            'bm25_rank': 50,
        },
        {
            'candidate_present': True,
            'doc_id': 'tail-strong',
            'fused_rank': 3,
            'bm25_rank': 1,
        },
    ]

    ranked = rerank_with_slot_admission(
        rows,
        admission_feature='bm25_rr',
        preserve_top_k=1,
    )

    assert [row['doc_id'] for row in ranked] == [
        'head',
        'tail-strong',
        'tail-weak',
    ]


def test_evaluate_variant_counts_candidate_misses_in_denominator() -> None:
    rows = [
        {
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': 'd1',
            'fused_rank': 1,
            'label': 1,
            'query_id': 'q1',
            'rel_score': 1.0,
        },
        {
            'candidate_present': False,
            'dataset': 'toy',
            'doc_id': 'd2',
            'fused_rank': None,
            'label': 1,
            'query_id': 'q1',
            'rel_score': 1.0,
        },
    ]

    metrics = evaluate_variant(
        rows,
        admission_feature=None,
        preserve_top_k=0,
    )

    assert metrics['macro']['candidate_upper_bound'] == 0.5
    assert metrics['macro']['recall_at_100'] == 0.5


def test_guard_rejects_dataset_recall_regression() -> None:
    baseline = {
        'dataset_macro': {
            'toy': {
                'candidate_upper_bound': 1.0,
                'map_at_100': 1.0,
                'mrr_at_20': 1.0,
                'ndcg_at_10': 1.0,
                'recall_at_100': 1.0,
            },
        },
        'macro': {
            'candidate_upper_bound': 1.0,
            'map_at_100': 1.0,
            'mrr_at_20': 1.0,
            'ndcg_at_10': 1.0,
            'recall_at_100': 1.0,
        },
    }
    candidate = {
        'dataset_macro': {
            'toy': {
                'candidate_upper_bound': 1.0,
                'map_at_100': 1.0,
                'mrr_at_20': 1.0,
                'ndcg_at_10': 1.0,
                'recall_at_100': 0.5,
            },
        },
        'macro': {
            'candidate_upper_bound': 1.0,
            'map_at_100': 1.0,
            'mrr_at_20': 1.0,
            'ndcg_at_10': 1.0,
            'recall_at_100': 0.5,
        },
    }

    guard = guard_variant(baseline=baseline, candidate=candidate)

    assert guard['status'] == 'rejected'
    assert guard['harmed_datasets'] == ['toy']
    assert 'recall_positive' in guard['failed_checks']
