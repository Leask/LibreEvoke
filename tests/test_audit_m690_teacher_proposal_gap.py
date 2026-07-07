from scripts.audit_m690_teacher_proposal_gap import compare_sources
from scripts.audit_m690_teacher_proposal_gap import recall_bearing
from scripts.audit_m690_teacher_proposal_gap import safe_candidate


def item(recall: float, *, top95: float = 1.0) -> dict:
    return {
        'metrics': {
            'candidate_upper_bound': 1.0,
            'map_at_100': recall,
            'mrr_at_20': recall,
            'ndcg_at_10': recall,
            'recall_at_100': recall,
        },
        'top95_overlap': top95,
    }


def test_recall_and_safe_flags() -> None:
    baseline = item(0.5)
    candidate = item(0.75, top95=0.998)

    assert recall_bearing(baseline, candidate, tolerance=1e-12)
    assert safe_candidate(
        baseline,
        candidate,
        tolerance=1e-12,
        top95_floor=0.997,
    )


def test_compare_sources_counts_teacher_only_recall() -> None:
    m683_rows = [{
        'baseline': item(0.5),
        'dataset': 'd',
        'm674': item(0.5),
        'query_id': 'q1',
        'rank_safe_oracle': item(0.8),
        'support_safe_oracle': item(0.8),
    }]
    m687_rows = {
        ('d', 'q1'): {
            'atom_delta_all': item(0.5),
            'baseline': item(0.5),
        },
    }

    result = compare_sources(
        m683_rows=m683_rows,
        m687_rows=m687_rows,
        tolerance=1e-12,
        top95_floor=0.997,
    )

    assert result['sources']['m683_rank_safe_oracle']['recall_bearing_rows'] == 1
    assert result['sources']['m687_atom_delta_all']['recall_bearing_rows'] == 0
    assert result['overlap']['rank_recall_only'] == 1
