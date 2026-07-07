from argparse import Namespace
from collections import Counter

from scripts.audit_m693_retrieval_teacher_atom_source_coverage import add_visibility_counts
from scripts.audit_m693_retrieval_teacher_atom_source_coverage import head_rows
from scripts.audit_m693_retrieval_teacher_atom_source_coverage import rows_for_doc_ids
from scripts.audit_m693_retrieval_teacher_atom_source_coverage import source_pools
from scripts.audit_m693_retrieval_teacher_atom_source_coverage import summarize_source
from scripts.audit_m693_retrieval_teacher_atom_source_coverage import unique_rows


def test_unique_rows_preserves_first_doc_occurrence() -> None:
    rows = [{'doc_id': 'd1', 'x': 1}, {'doc_id': 'd1', 'x': 2}, {'doc_id': 'd2'}]

    assert unique_rows(rows) == [{'doc_id': 'd1', 'x': 1}, {'doc_id': 'd2'}]


def test_head_rows_sorts_by_rank_and_ignores_missing_rank() -> None:
    rows = [
        {'doc_id': 'd3', 'bm25_rank': None},
        {'doc_id': 'd2', 'bm25_rank': 2},
        {'doc_id': 'd1', 'bm25_rank': 1},
    ]

    assert [row['doc_id'] for row in head_rows(rows, key='bm25_rank', limit=2)] == [
        'd1',
        'd2',
    ]


def test_rows_for_doc_ids_filters_bm25_teacher_events() -> None:
    by_doc = {
        'd1': {'doc_id': 'd1', 'bm25_rank': 10},
        'd2': {'doc_id': 'd2', 'bm25_rank': 200},
    }
    events = [
        {
            'positive_doc_features': {'bm25_rank': 10},
            'positive_doc_id': 'd1',
            'teacher_sources': ['bm25_high_rank_positive'],
        },
        {
            'positive_doc_features': {'bm25_rank': 200},
            'positive_doc_id': 'd2',
            'teacher_sources': [],
        },
    ]

    rows = rows_for_doc_ids(by_doc_id=by_doc, events=events, predicate='bm25_high')

    assert rows == [{'doc_id': 'd1', 'bm25_rank': 10}]


def test_source_pools_adds_inference_and_teacher_sources() -> None:
    args = Namespace(bm25_head_size=1, fused_head_size=1, p1_head_size=1)
    feature_rows = [
        {'doc_id': 'tail', 'bm25_rank': 20, 'fused_rank': 200, 'p1_rank': 200},
        {'doc_id': 'bm25', 'bm25_rank': 1, 'fused_rank': 50, 'p1_rank': 60},
        {'doc_id': 'p1', 'bm25_rank': 30, 'fused_rank': 40, 'p1_rank': 1},
        {'doc_id': 'teacher', 'bm25_rank': 300, 'fused_rank': 300, 'p1_rank': 300},
    ]
    events = [{'positive_doc_id': 'teacher', 'positive_doc_features': {}}]

    pools = source_pools(
        args=args,
        current=[feature_rows[0]],
        events=events,
        feature_rows=feature_rows,
    )

    assert [row['doc_id'] for row in pools['current_plus_bm25_head']] == [
        'tail',
        'bm25',
    ]
    assert [row['doc_id'] for row in pools['current_plus_p1_head']] == [
        'tail',
        'p1',
    ]
    assert [row['doc_id'] for row in pools['teacher_positive_only']] == [
        'teacher',
    ]


def test_summarize_source_reports_atom_visibility() -> None:
    counter: Counter[str] = Counter()
    add_visibility_counts(
        counter,
        source='current_tail',
        target_atoms={1, 2, 3},
        visible_atoms={2, 3, 4},
    )

    summary = summarize_source(counter, 'current_tail')

    assert summary['rows'] == 1
    assert summary['visible_target_atoms'] == 2
    assert summary['atom_visibility_share'] == 2 / 3
    assert summary['any_hit_rows'] == 1
    assert summary['full_hit_rows'] == 0
