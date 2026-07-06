from scripts.probe_m610_guarded_admission import AdmissionConfig
from scripts.probe_m610_guarded_admission import positive_gap_counts
from scripts.probe_m610_guarded_admission import rerank_rows


def candidate(
    doc_id: str,
    *,
    bm25_rank: int | None,
    fused_rank: int,
    label: int,
    p1_rank: int | None,
) -> dict:
    return {
        'bm25_rank': bm25_rank,
        'candidate_present': True,
        'dataset': 'demo',
        'doc_id': doc_id,
        'fused_rank': fused_rank,
        'label': label,
        'p1_rank': p1_rank,
        'query_id': 'q1',
        'rel_score': 1.0 if label else 0.0,
    }


def test_slot_admission_preserves_head_and_admits_rrf_tail() -> None:
    rows = [
        candidate('head', bm25_rank=1, fused_rank=1, label=0, p1_rank=1),
        candidate('weak', bm25_rank=200, fused_rank=2, label=0, p1_rank=200),
        candidate('tail', bm25_rank=2, fused_rank=3, label=1, p1_rank=2),
    ]
    config = AdmissionConfig(
        mode='slot_admission',
        preserve_top_k=1,
        rrf_k=10.0,
        p1_weight=1.0,
        bm25_weight=1.0,
        fused_weight=0.0,
    )

    ranked = rerank_rows(rows, config=config)

    assert [row['doc_id'] for row in ranked] == ['head', 'tail', 'weak']


def test_positive_gap_counts_separates_under_ranked_and_miss() -> None:
    group = {
        'candidate_doc_ids': {
            'top',
            'tail',
            *{f'filler-{index}' for index in range(101)},
        },
        'candidate_rows': [
            candidate('top', bm25_rank=1, fused_rank=1, label=1, p1_rank=1),
            *[
                candidate(
                    f'filler-{index}',
                    bm25_rank=2 + index,
                    fused_rank=2 + index,
                    label=0,
                    p1_rank=2 + index,
                )
                for index in range(101)
            ],
            candidate('tail', bm25_rank=150, fused_rank=150, label=1, p1_rank=150),
        ],
        'qrels': {'top': 1.0, 'tail': 1.0, 'missing': 1.0},
    }

    counts = positive_gap_counts(group, config=None)

    assert counts == {
        'candidate_miss': 1,
        'positive_count': 3,
        'top100_hit': 1,
        'under_ranked': 1,
    }
