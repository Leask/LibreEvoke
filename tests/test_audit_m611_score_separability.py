from scripts.audit_m611_score_separability import auc_from_values
from scripts.audit_m611_score_separability import summarize_oracle_slots
from scripts.audit_m611_score_separability import summarize_feature_query_pairwise
from scripts.audit_m611_score_separability import group_examples


def row(
    doc_id: str,
    *,
    candidate_present: bool = True,
    fused_rank: int,
    label: int,
    p1_score: float,
) -> dict:
    return {
        'candidate_present': candidate_present,
        'dataset': 'demo',
        'doc_id': doc_id,
        'fused_rank': fused_rank,
        'label': label,
        'p1_score': p1_score,
        'query_id': 'q1',
    }


def test_auc_from_values_counts_ties_as_half() -> None:
    assert auc_from_values([2.0], [1.0]) == 1.0
    assert auc_from_values([1.0], [2.0]) == 0.0
    assert auc_from_values([1.0], [1.0]) == 0.5


def test_query_pairwise_separability_uses_same_query_pairs() -> None:
    rows = [
        row('neg', fused_rank=90, label=0, p1_score=0.1),
        row('pos', fused_rank=120, label=1, p1_score=0.9),
    ]
    examples = group_examples(rows, bottom_start_rank=80, top_k=100)

    summary = summarize_feature_query_pairwise(examples, feature='p1_score')

    assert summary['pair_count'] == 1
    assert summary['query_pairwise_auc'] == 1.0
    assert summary['dataset_auc'] == {'demo': 1.0}


def test_oracle_bottom_slot_ceiling_is_limited_by_negative_slots() -> None:
    rows = [
        row('hit', fused_rank=1, label=1, p1_score=1.0),
        row('neg-a', fused_rank=99, label=0, p1_score=0.0),
        row('neg-b', fused_rank=100, label=0, p1_score=0.0),
        row('under-a', fused_rank=101, label=1, p1_score=0.9),
        row('under-b', fused_rank=102, label=1, p1_score=0.8),
        row('under-c', fused_rank=103, label=1, p1_score=0.7),
        row(
            'miss',
            candidate_present=False,
            fused_rank=999,
            label=1,
            p1_score=0.0,
        ),
    ]

    summary = summarize_oracle_slots(rows, preserve_top_k=98, top_k=100)

    assert summary['positive_count'] == 5
    assert summary['candidate_recall'] == 0.8
    assert summary['oracle_extra_hits'] == 2
    assert summary['oracle_recall_delta_micro'] == 0.4
