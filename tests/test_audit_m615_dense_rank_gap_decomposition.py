from scripts.audit_m615_dense_rank_gap_decomposition import update_negative_stats
from scripts.audit_m615_dense_rank_gap_decomposition import update_positive_stats
from scripts.audit_m615_dense_rank_gap_decomposition import summarize_stats


def test_positive_decomposition_counts_dense_and_fusion_modes() -> None:
    stats: dict[str, float] = {}
    values: dict[str, list[float]] = {}

    update_positive_stats(
        row={
            'candidate_present': True,
            'p1_rank': 20,
            'fused_rank': 120,
            'bm25_rank': 400,
            'p1_zscore': 1.0,
        },
        dense_rank=5,
        stats=stats,
        values=values,
        top_k=100,
    )
    update_positive_stats(
        row={
            'candidate_present': True,
            'p1_rank': 120,
            'fused_rank': 40,
            'bm25_rank': 10,
            'p1_zscore': 0.1,
        },
        dense_rank=None,
        stats=stats,
        values=values,
        top_k=100,
    )

    summary = summarize_stats(stats, values)

    assert summary['positive_count'] == 2
    assert summary['under_ranked'] == 1
    assert summary['under_ranked_dense_hit'] == 1
    assert summary['p1_hit_lost_by_fusion'] == 1
    assert summary['p1_miss_rescued_by_fusion'] == 1
    assert summary['bm25_hit_rescued_by_fusion'] == 1
    assert summary['under_ranked_dense_hit_share'] == 1.0


def test_negative_topk_dense_hit_rate_is_counted() -> None:
    stats: dict[str, float] = {}
    values: dict[str, list[float]] = {}

    update_negative_stats(
        row={'fused_rank': 90, 'p1_zscore': 0.5},
        dense_rank=7,
        stats=stats,
        values=values,
        top_k=100,
    )
    update_negative_stats(
        row={'fused_rank': 150, 'p1_zscore': 2.0},
        dense_rank=3,
        stats=stats,
        values=values,
        top_k=100,
    )

    summary = summarize_stats(stats, values)

    assert summary['false_topk_count'] == 1
    assert summary['false_topk_dense_hit'] == 1
    assert summary['false_topk_dense_hit_rate'] == 1.0
