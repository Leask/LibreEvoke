#!/usr/bin/env python3
"""Evaluate M670 BM25 rescue admission on native same-query hybrid rows.

M673 keeps the native II-42 SQL path as the source of candidates and feature
values.  It does not train a model and does not scan the full corpus in
Python.  The only intervention is the frozen M670 rule:

    preserve the fused top-k head, reorder only the tail by BM25 raw score.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_p1_native_atoms_pg import DEFAULT_BASE_SCHEMA
from evaluate_p1_native_atoms_pg import DEFAULT_DSN
from evaluate_p1_native_atoms_pg import filter_query_atoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from evaluate_p1_native_atoms_pg import parse_query_atoms
from evaluate_p1_native_atoms_pg import plain_text_to_raw_terms
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from evaluate_p1_native_atoms_pg import qident
from evaluate_p1_native_atoms_pg import query_set_identity
from evaluate_p1_native_atoms_pg import read_query_ids


DEFAULT_OUTPUT_ROOT = Path('runs/m673_native_bm25_rescue_same_query_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate native same-query M670 BM25 rescue admission.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--index-regclass', required=True)
    parser.add_argument('--doc-atom-table', required=True)
    parser.add_argument('--docs-table', required=True)
    parser.add_argument('--query-atoms-jsonl', type=Path, required=True)
    parser.add_argument('--bm25-index-regclass', required=True)
    parser.add_argument('--query-id-field', default='id')
    parser.add_argument('--query-ids-file', type=Path)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--semantic-weight', type=float, default=0.875)
    parser.add_argument('--bm25-weight', type=float, default=0.125)
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--fusion', default='score')
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--preserve-top-k', type=int, default=98)
    parser.add_argument('--baseline-source-label', default='P1-a0125')
    parser.add_argument('--source-label', default='P1-a0125+M670')
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--surface', default='m673_native_bm25_rescue')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def source_index(names: Any, source: str) -> int | None:
    if not isinstance(names, list):
        return None
    for index, name in enumerate(names):
        if str(name) == source:
            return index
    return None


def array_value(values: Any, index: int | None) -> Any:
    if index is None or not isinstance(values, list):
        return None
    if index < 0 or index >= len(values):
        return None
    return values[index]


def numeric_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def query_native_hybrid_feature_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    doc_ord_map_table: str,
    query: Any,
) -> list[dict[str, Any]]:
    if not query.text:
        raise ValueError(f'query has no text for hybrid mode: {query.query_id}')

    docs_schema, docs_table = args.docs_table.split('.', 1)
    rows = conn.execute(
        sql.SQL("""
            WITH semantic_hits AS (
                SELECT q.rank, q.score, d.doc_ctid
                FROM ii42_index_semantic_query_internal(
                    {}::regclass,
                    %s::int4[],
                    %s::real[],
                    %s
                ) AS q
                JOIN {} d ON d.doc_ord = q.doc_ord
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    sh.doc_ctid,
                    sh.score::real,
                    sh.rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM semantic_hits sh
            ),
            bm25_candidates AS (
                SELECT c
                FROM ii42_hybrid_bm25_candidates(
                    'bm25',
                    {}::regclass,
                    %s,
                    %s::real,
                    %s,
                    %s
                ) AS c
            ),
            fused AS (
                SELECT *
                FROM ii42_hybrid_fuse_candidates(
                    ARRAY(
                        SELECT c FROM semantic_candidates
                        UNION ALL
                        SELECT c FROM bm25_candidates
                    ),
                    %s,
                    %s,
                    %s::real
                )
            )
            SELECT
                d.doc_id,
                f.score,
                f.source_count,
                f.source_names,
                f.raw_values,
                f.normalized_scores,
                f.weighted_scores,
                f.ranks
            FROM fused f
            JOIN {}.{} d ON d.ctid = f.ctid
            ORDER BY f.score DESC, d.doc_id
        """).format(
            sql.Literal(args.index_regclass),
            qident('pg_temp', doc_ord_map_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            args.semantic_candidate_k,
            args.semantic_weight,
            args.semantic_normalizer,
            plain_text_to_raw_terms(query.text),
            args.bm25_weight,
            args.bm25_candidate_k,
            args.bm25_normalizer,
            args.k,
            args.fusion,
            args.rrf_k,
        ),
    ).fetchall()

    feature_rows = []
    for fused_rank, row in enumerate(rows, start=1):
        source_names = list(row[3] or [])
        raw_values = list(row[4] or [])
        normalized_scores = list(row[5] or [])
        weighted_scores = list(row[6] or [])
        ranks = list(row[7] or [])
        bm25_index = source_index(source_names, 'bm25')
        sae_index = source_index(source_names, 'sae')
        feature_rows.append({
            'bm25_rank': int_or_none(array_value(ranks, bm25_index)),
            'bm25_score': numeric_or_none(array_value(raw_values, bm25_index)),
            'bm25_weighted_score': numeric_or_none(
                array_value(weighted_scores, bm25_index),
            ),
            'doc_id': str(row[0]),
            'fused_rank': fused_rank,
            'fused_score': float(row[1]),
            'p1_rank': int_or_none(array_value(ranks, sae_index)),
            'p1_score': numeric_or_none(array_value(raw_values, sae_index)),
            'p1_weighted_score': numeric_or_none(
                array_value(weighted_scores, sae_index),
            ),
            'source_count': int(row[2]),
            'source_names': source_names,
            'source_normalized_scores': normalized_scores,
            'source_ranks': ranks,
        })
    return feature_rows


def baseline_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            int(row.get('fused_rank') or 1_000_000_000),
            str(row['doc_id']),
        ),
    )


def m670_order(
    rows: list[dict[str, Any]],
    *,
    preserve_top_k: int,
) -> list[dict[str, Any]]:
    ranked = baseline_order(rows)
    if preserve_top_k >= len(ranked):
        return ranked
    preserved = ranked[:preserve_top_k]
    tail = ranked[preserve_top_k:]
    admitted = sorted(
        tail,
        key=lambda row: (
            -(row.get('bm25_score') or 0.0),
            int(row.get('fused_rank') or 1_000_000_000),
            str(row['doc_id']),
        ),
    )
    return preserved + admitted


def summarize(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: mean([
            float(row['metrics'][key])
            for row in per_query
        ])
        for key in METRIC_KEYS
    }
    identity = query_set_identity(per_query)
    summary['query_count'] = identity['query_count']
    summary['query_ids_sha256'] = identity['query_ids_sha256']
    return summary


def metric_deltas(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, float]:
    return {
        key: float(candidate.get(key, 0.0)) - float(baseline.get(key, 0.0))
        for key in METRIC_KEYS
    }


def guard_result(
    *,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    delta = metric_deltas(baseline, candidate)
    checks = {
        'candidate_upper_bound_unchanged': abs(
            delta['candidate_upper_bound'],
        ) <= 1.0e-12,
        'map_non_negative': delta['map_at_100'] >= -1.0e-12,
        'mrr_guard': delta['mrr_at_20'] >= -1.0e-12,
        'ndcg_guard': delta['ndcg_at_10'] >= -1.0e-12,
        'recall_positive': delta['recall_at_100'] > 0.0,
        'same_query_identity': (
            baseline.get('query_ids_sha256')
            == candidate.get('query_ids_sha256')
        ),
    }
    failed = [key for key, ok in checks.items() if not ok]
    return {
        'checks': checks,
        'failed_checks': failed,
        'macro_delta': delta,
        'status': 'accepted' if not failed else 'rejected',
    }


def write_eval_style_outputs(
    *,
    args: argparse.Namespace,
    baseline_summary: dict[str, Any],
    candidate_summary: dict[str, Any],
) -> list[str]:
    if args.eval_root is None:
        return []
    written = []
    for source, summary in (
        (args.baseline_source_label, baseline_summary),
        (args.source_label, candidate_summary),
    ):
        output_path = (
            args.eval_root
            / args.surface
            / args.dataset
            / source
            / 'eval.json'
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps({
                'dataset': args.dataset,
                'preserve_top_k': args.preserve_top_k,
                'query_set': {
                    'query_count': summary['query_count'],
                    'query_ids_sha256': summary['query_ids_sha256'],
                },
                'schema': 'm673_native_bm25_rescue_eval_v1',
                'source': source,
                'summary': summary,
                'surface': args.surface,
            }, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        written.append(str(output_path))
    return written


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    queries = parse_query_atoms(
        args.query_atoms_jsonl,
        id_field=args.query_id_field,
    )
    queries = filter_query_atoms(
        queries,
        query_ids=read_query_ids(args.query_ids_file),
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]

    baseline_query_rows = []
    candidate_query_rows = []
    feature_row_count = 0
    with psycopg.connect(args.dsn) as conn:
        doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=args)
        qrels = load_qrels(
            conn,
            schema=args.base_schema,
            dataset=args.dataset,
        )
        for query in queries:
            if query.query_id not in qrels:
                continue
            feature_rows = query_native_hybrid_feature_rows(
                conn,
                args=args,
                doc_ord_map_table=doc_ord_map_table,
                query=query,
            )
            feature_row_count += len(feature_rows)
            baseline_docs = [row['doc_id'] for row in baseline_order(feature_rows)]
            candidate_docs = [
                row['doc_id']
                for row in m670_order(
                    feature_rows,
                    preserve_top_k=args.preserve_top_k,
                )
            ]
            baseline_query_rows.append({
                'candidate_count': len(baseline_docs),
                'metrics': metrics_for_query(
                    baseline_docs,
                    qrels[query.query_id],
                    candidate_k=args.k,
                ),
                'query_id': query.query_id,
            })
            candidate_query_rows.append({
                'candidate_count': len(candidate_docs),
                'metrics': metrics_for_query(
                    candidate_docs,
                    qrels[query.query_id],
                    candidate_k=args.k,
                ),
                'query_id': query.query_id,
            })

    baseline_summary = summarize(baseline_query_rows)
    candidate_summary = summarize(candidate_query_rows)
    guard = guard_result(
        baseline=baseline_summary,
        candidate=candidate_summary,
    )
    payload = {
        'baseline': {
            'query_rows': baseline_query_rows,
            'summary': baseline_summary,
        },
        'baseline_source_label': args.baseline_source_label,
        'candidate': {
            'query_rows': candidate_query_rows,
            'summary': candidate_summary,
        },
        'config': {
            'bm25_candidate_k': args.bm25_candidate_k,
            'bm25_weight': args.bm25_weight,
            'fusion': args.fusion,
            'k': args.k,
            'preserve_top_k': args.preserve_top_k,
            'semantic_candidate_k': args.semantic_candidate_k,
            'semantic_weight': args.semantic_weight,
        },
        'created_at_unix': time.time(),
        'dataset': args.dataset,
        'elapsed_seconds': time.monotonic() - started,
        'eval_style_outputs': write_eval_style_outputs(
            args=args,
            baseline_summary=baseline_summary,
            candidate_summary=candidate_summary,
        ),
        'feature_row_count': feature_row_count,
        'guard': guard,
        'schema': 'm673_native_bm25_rescue_same_query_v1',
        'source_label': args.source_label,
        'surface': args.surface,
    }
    output_json = args.output_json or (
        args.output_root / f'{args.dataset}_m673_native_bm25_rescue.json'
    )
    output_md = args.output_md or (
        args.output_root / f'{args.dataset}_m673_native_bm25_rescue.md'
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    render_markdown(output_md, payload)
    return payload


def render_markdown(path: Path, payload: dict[str, Any]) -> None:
    baseline = payload['baseline']['summary']
    candidate = payload['candidate']['summary']
    guard = payload['guard']
    lines = [
        '# M673 Native BM25 Rescue Same-Query Evaluation',
        '',
        f"- Dataset: `{payload['dataset']}`",
        f"- Source: `{payload['source_label']}`",
        f"- Baseline: `{payload['baseline_source_label']}`",
        f"- preserve_top_k: `{payload['config']['preserve_top_k']}`",
        f"- guard status: `{guard['status']}`",
        f"- failed checks: `{guard['failed_checks']}`",
        f"- query_count: `{candidate['query_count']}`",
        '',
        '| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        metric_row(payload['baseline_source_label'], baseline),
        metric_row(payload['source_label'], candidate),
        '',
        '## Delta',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ]
    for key, value in guard['macro_delta'].items():
        lines.append(f'| `{key}` | {value:+.6f} |')
    lines.extend([
        '',
        '## Conclusion',
        '',
        conclusion_text(payload),
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def metric_row(label: str, row: dict[str, Any]) -> str:
    return (
        f"| `{label}` | {row['candidate_upper_bound']:.6f} | "
        f"{row['recall_at_100']:.6f} | {row['map_at_100']:.6f} | "
        f"{row['ndcg_at_10']:.6f} | {row['mrr_at_20']:.6f} |"
    )


def conclusion_text(payload: dict[str, Any]) -> str:
    if payload['guard']['status'] == 'accepted':
        return (
            'The frozen M670 rule survives native same-query execution on this '
            'dataset.  Expand to more datasets before training a richer '
            'second-stage scorer.'
        )
    return (
        'The frozen M670 rule does not pass the native same-query gate on this '
        'dataset.  Do not promote the replay signal until this failure is '
        'explained or fixed.'
    )


def main() -> int:
    payload = run(parse_args())
    print(json.dumps({
        'dataset': payload['dataset'],
        'guard_status': payload['guard']['status'],
        'macro_delta': payload['guard']['macro_delta'],
        'query_count': payload['candidate']['summary']['query_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
