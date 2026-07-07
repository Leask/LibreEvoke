import argparse
from pathlib import Path

from scripts.run_m674_native_bm25_rescue_sweep import best_accepted
from scripts.run_m674_native_bm25_rescue_sweep import build_eval_args
from scripts.run_m674_native_bm25_rescue_sweep import DEFAULT_SHARED15_SCHEMA
from scripts.run_m674_native_bm25_rescue_sweep import m670_source
from scripts.run_m674_native_bm25_rescue_sweep import parse_ints
from scripts.run_m674_native_bm25_rescue_sweep import relation_suffix
from scripts.run_m674_native_bm25_rescue_sweep import row_harms
from scripts.run_m674_native_bm25_rescue_sweep import summarize_k
from scripts.run_m674_native_bm25_rescue_sweep import surface_for


def test_relation_suffix_matches_existing_shared15_tables() -> None:
    assert DEFAULT_SHARED15_SCHEMA == 'ii42_shared15'
    assert relation_suffix('trec-covid') == 'trec_covid'
    assert relation_suffix('webis-touche2020') == 'webis_touche2020'
    assert relation_suffix('dbpedia-entity') == 'dbpedia_entity'


def test_parse_ints_rejects_empty_grid() -> None:
    assert parse_ints('95, 98,99') == [95, 98, 99]
    try:
        parse_ints(' , ')
    except ValueError as exc:
        assert 'expected at least one integer' in str(exc)
    else:
        raise AssertionError('empty preserve-top-k grid was accepted')


def test_build_eval_args_uses_native_shared15_paths(tmp_path: Path) -> None:
    args = argparse.Namespace(
        base_schema='ii42_shared15',
        bm25_candidate_k=1000,
        bm25_weight=0.125,
        dsn='postgresql:///postgres',
        eval_root=tmp_path / 'evals',
        k=1000,
        limit_queries=0,
        output_root=tmp_path,
        query_atoms_root=tmp_path / 'atoms',
        semantic_candidate_k=1000,
        semantic_weight=0.875,
    )

    eval_args = build_eval_args(
        args,
        dataset='trec-covid',
        preserve_top_k=98,
    )

    assert eval_args.bm25_index_regclass == (
        'ii42_shared15.docs_trec_covid_bm25_idx'
    )
    assert eval_args.doc_atom_table == (
        'ii42_p1_shared15.trec_covid_p1_a0125_atoms'
    )
    assert eval_args.source_label == 'P1-a0125+M670-k98'
    assert eval_args.surface == 'm674_shared15_k98'
    assert eval_args.query_atoms_jsonl == (
        tmp_path / 'atoms' / 'trec-covid' / 'queries.p1_atoms.jsonl'
    )


def metric_row(
    dataset: str,
    source: str,
    *,
    cub: float = 0.9,
    recall: float = 0.8,
    ndcg: float = 0.7,
    mrr: float = 0.6,
    map_score: float = 0.5,
) -> dict[str, object]:
    return {
        'dataset': dataset,
        'source': source,
        'summary': {
            'candidate_upper_bound': cub,
            'map_at_100': map_score,
            'mrr_at_20': mrr,
            'ndcg_at_10': ndcg,
            'recall_at_100': recall,
        },
    }


def test_row_harms_only_allows_no_cub_ndcg_mrr_regression() -> None:
    matrix = {
        'rows': [
            metric_row('demo', 'P1-a0125'),
            metric_row(
                'demo',
                m670_source(98),
                cub=0.9,
                recall=0.81,
                ndcg=0.699,
                mrr=0.6,
            ),
        ],
    }

    harms = row_harms(matrix, datasets=['demo'], preserve_top_k=98)

    assert harms == [
        {
            'dataset': 'demo',
            'delta': {
                'candidate_upper_bound': 0.0,
                'map_at_100': 0.0,
                'mrr_at_20': 0.0,
                'ndcg_at_10': -0.0010000000000000009,
                'recall_at_100': 0.010000000000000009,
            },
            'failed': ['ndcg_at_10'],
        },
    ]


def test_summarize_k_accepts_only_same_query_positive_recall() -> None:
    source = m670_source(98)
    matrix = {
        'macro': {
            'P1-a0125': metric_row('macro', 'P1-a0125')['summary'],
            source: metric_row(
                'macro',
                source,
                recall=0.82,
                map_score=0.51,
            )['summary'],
        },
        'matrix_json': 'matrix.json',
        'matrix_md': 'matrix.md',
        'query_identity_consistency': {'consistent': True},
        'rows': [
            metric_row('demo', 'P1-a0125'),
            metric_row('demo', source, recall=0.82, map_score=0.51),
        ],
        'surface': surface_for(98),
    }

    summary = summarize_k(
        datasets=['demo'],
        matrix=matrix,
        preserve_top_k=98,
    )

    assert summary['accepted'] is True
    assert summary['dataset_harms'] == []
    assert summary['macro_delta_vs_p1_a0125']['recall_at_100'] > 0.0


def test_best_accepted_prefers_recall_then_map() -> None:
    rows = [
        {
            'accepted': True,
            'macro_delta_vs_p1_a0125': {
                'map_at_100': 0.2,
                'recall_at_100': 0.01,
            },
            'preserve_top_k': 99,
        },
        {
            'accepted': True,
            'macro_delta_vs_p1_a0125': {
                'map_at_100': 0.0,
                'recall_at_100': 0.02,
            },
            'preserve_top_k': 95,
        },
    ]

    assert best_accepted(rows)['preserve_top_k'] == 95
