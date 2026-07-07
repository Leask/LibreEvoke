from scripts.audit_m689_recall_bearing_atom_visibility import classify_row
from scripts.audit_m689_recall_bearing_atom_visibility import summarize_classified


def source_row(recall: float) -> dict:
    return {
        'metrics': {
            'candidate_upper_bound': 1.0,
            'map_at_100': recall,
            'mrr_at_20': recall,
            'ndcg_at_10': recall,
            'recall_at_100': recall,
        },
        'query_id': 'q',
        'top95_overlap': 1.0,
    }


def row(*, label: int, recall_after: float) -> dict:
    return {
        'atom_delta_all': source_row(recall_after),
        'baseline': source_row(0.5),
        'dataset': 'd',
        'label': label,
        'label_reasons': [] if label else ['map_drop'],
        'query_id': 'q',
        'split': 'train',
    }


def test_classify_row_marks_safe_recall_bearing() -> None:
    classified = classify_row(row(label=1, recall_after=0.75), tolerance=1e-12)

    assert classified['safe']
    assert classified['recall_bearing']
    assert classified['safe_recall_bearing']


def test_summarize_classified_counts_visibility() -> None:
    rows = [
        classify_row(row(label=1, recall_after=0.75), tolerance=1e-12),
        classify_row(row(label=0, recall_after=0.8), tolerance=1e-12),
        classify_row(row(label=1, recall_after=0.5), tolerance=1e-12),
    ]

    summary = summarize_classified(rows)

    assert summary['rows'] == 3
    assert summary['safe_rows'] == 2
    assert summary['recall_bearing_rows'] == 2
    assert summary['safe_recall_bearing_rows'] == 1
    assert summary['unsafe_recall_bearing_rows'] == 1
