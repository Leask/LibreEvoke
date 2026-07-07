import json
from pathlib import Path

from scripts.build_m675_retrieval_posting_teacher import load_dense_top_docs
from scripts.build_m675_retrieval_posting_teacher import summarize
from scripts.build_m675_retrieval_posting_teacher import support_stats


def test_load_dense_top_docs_reads_top_k_jsonl(tmp_path: Path) -> None:
    dense_dir = tmp_path / 'demo'
    dense_dir.mkdir()
    (dense_dir / 'dense_rankings.jsonl').write_text(
        json.dumps({
            'doc_ids': ['d1', 'd2', 'd3'],
            'query_id': 'q1',
        })
        + '\n',
        encoding='utf-8',
    )

    dense = load_dense_top_docs(tmp_path, dataset='demo', top_k=2)

    assert dense == {'q1': {'d1', 'd2'}}


def test_support_stats_counts_shared_and_missing_head_atoms() -> None:
    stats = support_stats(
        doc_atoms={
            'atom_ids': [5, 7, 9, 11],
            'atom_impacts': [0.5, -3.0, 2.0, 1.0],
        },
        doc_atom_head=3,
        query_atom_ids=[7, 11],
        query_atom_impacts=[0.25, -0.75],
    )

    assert stats['doc_top_head_missing'] == 1
    assert stats['doc_top_head_shared'] == 2
    assert stats['shared_atom_count'] == 2
    assert stats['shared_doc_abs_impact'] == 4.0
    assert stats['shared_query_abs_impact'] == 1.0


def test_summarize_reports_dense_miss_share_and_support_means() -> None:
    events = [
        {
            'dense_hit_at_100': False,
            'positive_doc_features': {'bm25_rank': 10},
            'positive_support': {
                'doc_top_head_missing': 8,
                'shared_atom_count': 4,
            },
        },
        {
            'dense_hit_at_100': True,
            'positive_doc_features': {'bm25_rank': 2},
            'positive_support': {
                'doc_top_head_missing': 2,
                'shared_atom_count': 6,
            },
        },
    ]

    summary = summarize(events, {'promoted_positive': 2})

    assert summary['dense_miss_promoted_share'] == 0.5
    assert summary['mean_bm25_rank_for_promoted_positive'] == 6.0
    assert summary['mean_positive_doc_top_head_missing'] == 5.0
    assert summary['mean_positive_shared_atom_count'] == 5.0
    assert summary['promoted_positive_count'] == 2
