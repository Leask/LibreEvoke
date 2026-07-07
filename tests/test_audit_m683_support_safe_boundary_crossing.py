from scripts.audit_m683_support_safe_boundary_crossing import aggregate_sources
from scripts.audit_m683_support_safe_boundary_crossing import oracle_choice
from scripts.audit_m683_support_safe_boundary_crossing import passes_rank_gate
from scripts.audit_m683_support_safe_boundary_crossing import passes_support_gate
from scripts.audit_m683_support_safe_boundary_crossing import select_query_events
from scripts.audit_m683_support_safe_boundary_crossing import summarize_sources


def row(
    *,
    recall: float,
    cub: float = 1.0,
    ndcg: float = 0.5,
    mrr: float = 0.5,
    top95: float = 1.0,
    accepted: bool = False,
    event_count: int = 1,
) -> dict:
    return {
        'accepted': accepted,
        'event_count': event_count,
        'metrics': {
            'candidate_upper_bound': cub,
            'map_at_100': recall / 2.0,
            'mrr_at_20': mrr,
            'ndcg_at_10': ndcg,
            'recall_at_100': recall,
        },
        'query_id': 'q',
        'source': 'source',
        'target_hit_at_100': recall,
        'top95_overlap': top95,
        'variant': 'variant',
    }


def test_select_query_events_prefers_dense_miss_then_rank() -> None:
    events = [
        {
            'dense_hit_at_100': True,
            'positive_doc_features': {'bm25_rank': 1, 'fused_rank': 2},
            'positive_doc_id': 'dense-hit',
        },
        {
            'dense_hit_at_100': False,
            'positive_doc_features': {'bm25_rank': 5, 'fused_rank': 4},
            'positive_doc_id': 'miss-low',
        },
        {
            'dense_hit_at_100': False,
            'positive_doc_features': {'bm25_rank': 10, 'fused_rank': 3},
            'positive_doc_id': 'miss-high',
        },
    ]

    selected = select_query_events(events, max_events=2)

    assert [event['positive_doc_id'] for event in selected] == [
        'miss-high',
        'miss-low',
    ]


def test_support_and_rank_gates_require_floors() -> None:
    baseline = row(recall=0.5, cub=0.8, ndcg=0.6, mrr=0.7)
    support_ok = row(recall=0.6, cub=0.8, ndcg=0.5, mrr=0.7, top95=0.98)
    cub_drop = row(recall=0.6, cub=0.7, ndcg=0.7, mrr=0.7, top95=0.98)
    head_drop = row(recall=0.6, cub=0.8, ndcg=0.7, mrr=0.7, top95=0.9)
    rank_drop = row(recall=0.6, cub=0.8, ndcg=0.5, mrr=0.7, top95=0.98)

    assert passes_support_gate(
        baseline=baseline,
        candidate=support_ok,
        tolerance=0.0,
        top95_floor=0.97,
    )
    assert not passes_support_gate(
        baseline=baseline,
        candidate=cub_drop,
        tolerance=0.0,
        top95_floor=0.97,
    )
    assert not passes_support_gate(
        baseline=baseline,
        candidate=head_drop,
        tolerance=0.0,
        top95_floor=0.97,
    )
    assert not passes_rank_gate(
        baseline=baseline,
        candidate=rank_drop,
        tolerance=0.0,
        top95_floor=0.97,
    )


def test_oracle_choice_keeps_baseline_when_no_candidate_passes() -> None:
    baseline = row(recall=0.5, cub=0.8, top95=1.0)
    candidate = row(recall=0.9, cub=0.7, top95=1.0)

    selected = oracle_choice(
        baseline=baseline,
        candidates=[candidate],
        mode='support_safe',
        tolerance=0.0,
        top95_floor=0.97,
    )

    assert selected is baseline


def test_oracle_choice_marks_accepted_candidate() -> None:
    baseline = row(recall=0.5, cub=0.8, top95=1.0)
    candidate = row(recall=0.6, cub=0.8, top95=0.98)

    selected = oracle_choice(
        baseline=baseline,
        candidates=[candidate],
        mode='support_safe',
        tolerance=0.0,
        top95_floor=0.97,
    )

    assert selected is not candidate
    assert selected['accepted'] is True
    assert selected['source'] == 'support_safe'


def test_aggregate_sources_weights_metrics_and_targets() -> None:
    first = summarize_sources({
        'baseline': [row(recall=0.2, event_count=1)],
        'support_safe_oracle': [row(recall=0.4, accepted=True, event_count=1)],
    })
    second = summarize_sources({
        'baseline': [
            row(recall=0.6, event_count=0),
            row(recall=0.8, event_count=0),
        ],
        'support_safe_oracle': [
            row(recall=0.7, accepted=True, event_count=0),
            row(recall=0.9, accepted=True, event_count=0),
        ],
    })

    surface = aggregate_sources([
        {'dataset': 'a', 'summary': first},
        {'dataset': 'b', 'summary': second},
    ])

    assert surface['baseline']['query_count'] == 3
    assert surface['baseline']['event_query_count'] == 1
    assert round(surface['baseline']['recall_at_100'], 6) == 0.533333
    support = surface['sources']['support_safe_oracle']['summary']
    assert support['accepted_update_count'] == 3
    assert support['target_hit_at_100'] == 0.4
