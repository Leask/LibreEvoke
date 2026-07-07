from scripts.evaluate_m673_native_bm25_rescue_pg import guard_result
from scripts.evaluate_m673_native_bm25_rescue_pg import m670_order


def test_m670_order_preserves_head_and_admits_bm25_tail() -> None:
    rows = [
        {
            'bm25_score': 0.0,
            'doc_id': f'head_{rank}',
            'fused_rank': rank,
        }
        for rank in range(1, 99)
    ]
    rows.extend([
        {
            'bm25_score': 0.1,
            'doc_id': 'tail_low',
            'fused_rank': 99,
        },
        {
            'bm25_score': 10.0,
            'doc_id': 'tail_high',
            'fused_rank': 100,
        },
        {
            'bm25_score': 5.0,
            'doc_id': 'tail_mid',
            'fused_rank': 101,
        },
    ])

    reranked = m670_order(rows, preserve_top_k=98)

    assert [row['doc_id'] for row in reranked[:98]] == [
        f'head_{rank}'
        for rank in range(1, 99)
    ]
    assert [row['doc_id'] for row in reranked[98:]] == [
        'tail_high',
        'tail_mid',
        'tail_low',
    ]


def test_guard_accepts_same_query_recall_map_gain() -> None:
    baseline = {
        'candidate_upper_bound': 1.0,
        'map_at_100': 0.0,
        'mrr_at_20': 0.0,
        'ndcg_at_10': 0.0,
        'query_ids_sha256': 'same',
        'recall_at_100': 0.0,
    }
    candidate = {
        'candidate_upper_bound': 1.0,
        'map_at_100': 0.01,
        'mrr_at_20': 0.0,
        'ndcg_at_10': 0.0,
        'query_ids_sha256': 'same',
        'recall_at_100': 1.0,
    }

    guard = guard_result(baseline=baseline, candidate=candidate)

    assert guard['status'] == 'accepted'
    assert guard['failed_checks'] == []


def test_guard_rejects_query_identity_mismatch() -> None:
    baseline = {
        'candidate_upper_bound': 1.0,
        'map_at_100': 0.0,
        'mrr_at_20': 0.0,
        'ndcg_at_10': 0.0,
        'query_ids_sha256': 'left',
        'recall_at_100': 0.0,
    }
    candidate = {
        'candidate_upper_bound': 1.0,
        'map_at_100': 0.01,
        'mrr_at_20': 0.0,
        'ndcg_at_10': 0.0,
        'query_ids_sha256': 'right',
        'recall_at_100': 1.0,
    }

    guard = guard_result(baseline=baseline, candidate=candidate)

    assert guard['status'] == 'rejected'
    assert 'same_query_identity' in guard['failed_checks']
