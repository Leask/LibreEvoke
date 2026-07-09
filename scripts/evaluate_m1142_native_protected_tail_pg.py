#!/usr/bin/env python3
"""Evaluate protected-tail composition on native same-query candidate streams.

M1142 is a narrow engineering bridge from M1140/M1141 export replay to the
existing native II-42 SQL path.  It does not build a new index lifecycle.
Instead, it queries two already-published native semantic streams for the same
query set, protects the base top ranks, and appends the tail stream without
duplicates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_m673_native_bm25_rescue_pg import baseline_order
from evaluate_m673_native_bm25_rescue_pg import array_value
from evaluate_m673_native_bm25_rescue_pg import int_or_none
from evaluate_m673_native_bm25_rescue_pg import numeric_or_none
from evaluate_m673_native_bm25_rescue_pg import query_native_hybrid_feature_rows
from evaluate_m673_native_bm25_rescue_pg import source_index
from evaluate_p1_native_atoms_pg import DEFAULT_BASE_SCHEMA
from evaluate_p1_native_atoms_pg import DEFAULT_DSN
from evaluate_p1_native_atoms_pg import QueryAtoms
from evaluate_p1_native_atoms_pg import filter_query_atoms
from evaluate_p1_native_atoms_pg import load_qrels
from evaluate_p1_native_atoms_pg import metrics_for_query
from evaluate_p1_native_atoms_pg import parse_relation
from evaluate_p1_native_atoms_pg import plain_text_to_raw_terms
from evaluate_p1_native_atoms_pg import prepare_hybrid_doc_ord_map
from evaluate_p1_native_atoms_pg import qident
from evaluate_p1_native_atoms_pg import read_jsonl
from evaluate_p1_native_atoms_pg import query_set_identity
from evaluate_p1_native_atoms_pg import read_query_ids


DEFAULT_OUTPUT_ROOT = Path('runs/m1142_native_protected_tail_v1')
METRIC_KEYS = (
    'candidate_upper_bound',
    'map_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'recall_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Evaluate native protected-tail stream composition.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--docs-table', required=True)
    parser.add_argument('--bm25-index-regclass', required=True)
    parser.add_argument('--base-index-regclass', required=True)
    parser.add_argument('--base-doc-atom-table', required=True)
    parser.add_argument('--base-query-atoms-jsonl', type=Path, required=True)
    parser.add_argument('--tail-index-regclass', required=True)
    parser.add_argument('--tail-doc-atom-table', required=True)
    parser.add_argument('--tail-query-atoms-jsonl', type=Path, required=True)
    parser.add_argument(
        '--base-semantic-backend',
        choices=('model', 'table'),
        default='model',
    )
    parser.add_argument(
        '--tail-semantic-backend',
        choices=('model', 'table'),
        default='model',
    )
    parser.add_argument('--query-id-field', default='id')
    parser.add_argument('--query-ids-file', type=Path)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--semantic-candidate-k', type=int, default=1000)
    parser.add_argument('--bm25-candidate-k', type=int, default=1000)
    parser.add_argument('--base-semantic-weight', type=float, default=0.875)
    parser.add_argument('--base-bm25-weight', type=float, default=0.125)
    parser.add_argument('--tail-semantic-weight', type=float, default=0.875)
    parser.add_argument('--tail-bm25-weight', type=float, default=0.125)
    parser.add_argument(
        '--base-order-mode',
        choices=('native', 'm1132'),
        default='native',
    )
    parser.add_argument(
        '--tail-order-mode',
        choices=('native', 'm1132'),
        default='native',
    )
    parser.add_argument('--base-profile-alpha', type=float, default=0.60)
    parser.add_argument('--base-profile-gamma', type=float, default=1.00)
    parser.add_argument('--tail-profile-alpha', type=float, default=0.50)
    parser.add_argument('--tail-profile-gamma', type=float, default=0.50)
    parser.add_argument('--semantic-normalizer', default='zscore')
    parser.add_argument('--bm25-normalizer', default='zscore')
    parser.add_argument('--fusion', default='score')
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--protect-top-k', type=int, default=20)
    parser.add_argument('--baseline-source-label', default='P1-base')
    parser.add_argument('--tail-source-label', default='P1-tail')
    parser.add_argument('--source-label', default='P1+M1142-protected-tail')
    parser.add_argument('--surface', default='m1142_native_protected_tail')
    parser.add_argument('--eval-root', type=Path)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def stream_args(
    args: argparse.Namespace,
    *,
    doc_atom_table: str,
    index_regclass: str,
    query_atoms_jsonl: Path,
    semantic_weight: float,
    bm25_weight: float,
) -> argparse.Namespace:
    return argparse.Namespace(
        base_schema=args.base_schema,
        bm25_candidate_k=args.bm25_candidate_k,
        bm25_index_regclass=args.bm25_index_regclass,
        bm25_normalizer=args.bm25_normalizer,
        bm25_weight=bm25_weight,
        dataset=args.dataset,
        doc_atom_table=doc_atom_table,
        docs_table=args.docs_table,
        dsn=args.dsn,
        fusion=args.fusion,
        index_regclass=index_regclass,
        k=args.k,
        limit_queries=args.limit_queries,
        query_atoms_jsonl=query_atoms_jsonl,
        query_id_field=args.query_id_field,
        query_ids_file=args.query_ids_file,
        rrf_k=args.rrf_k,
        semantic_candidate_k=args.semantic_candidate_k,
        semantic_normalizer=args.semantic_normalizer,
        semantic_weight=semantic_weight,
    )


def load_query_map(args: argparse.Namespace, path: Path) -> dict[str, Any]:
    queries: list[QueryAtoms] = []
    for row in read_jsonl(path):
        query_id = row.get(args.query_id_field) or row.get('doc_id')
        if query_id is None:
            raise ValueError(f'{path}: row is missing query id')
        atom_ids = row.get('atom_ids')
        atom_impacts = row.get('atom_impacts')
        if atom_impacts is None:
            atom_impacts = row.get('atom_weights')
        if not isinstance(atom_ids, list):
            raise ValueError(f'{query_id}: atom_ids must be a list')
        if not isinstance(atom_impacts, list):
            raise ValueError(f'{query_id}: atom_impacts must be a list')
        if len(atom_ids) != len(atom_impacts):
            raise ValueError(f'{query_id}: atom_ids/atom_impacts mismatch')
        queries.append(
            QueryAtoms(
                query_id=str(query_id),
                text=str(row.get('text') or ''),
                atom_ids=[int(value) for value in atom_ids],
                atom_impacts=[float(value) for value in atom_impacts],
            ),
        )
    queries = filter_query_atoms(
        queries,
        query_ids=read_query_ids(args.query_ids_file),
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]
    return {query.query_id: query for query in queries}


def query_table_hybrid_feature_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    query: Any,
) -> list[dict[str, Any]]:
    if not query.text:
        raise ValueError(f'query has no text for hybrid mode: {query.query_id}')

    atom_schema, atom_table = parse_relation(args.doc_atom_table)
    docs_schema, docs_table = parse_relation(args.docs_table)
    rows = conn.execute(
        sql.SQL("""
            WITH query_atoms AS (
                SELECT atom_id, query_weight
                FROM unnest(%s::int4[], %s::real[])
                     AS q(atom_id, query_weight)
            ),
            candidate_docs AS MATERIALIZED (
                SELECT doc_id, atom_ids, atom_impacts
                FROM {}.{}
                WHERE atom_ids && %s::int4[]
            ),
            semantic_scored AS (
                SELECT
                    c.doc_id,
                    sum(q.query_weight * p.impact)::float8 AS score
                FROM candidate_docs c
                JOIN LATERAL unnest(c.atom_ids, c.atom_impacts)
                     AS p(atom_id, impact) ON true
                JOIN query_atoms q ON q.atom_id = p.atom_id
                GROUP BY c.doc_id
            ),
            semantic_ranked AS (
                SELECT
                    doc_id,
                    score,
                    row_number() OVER (
                        ORDER BY score DESC, doc_id
                    )::int4 AS rank
                FROM semantic_scored
                ORDER BY score DESC, doc_id
                LIMIT %s
            ),
            semantic_candidates AS (
                SELECT ii42_hybrid_candidate(
                    'sae',
                    d.ctid,
                    sr.score::real,
                    sr.rank,
                    %s::real,
                    %s,
                    'higher_is_better'
                ) AS c
                FROM semantic_ranked sr
                JOIN {}.{} d ON d.doc_id = sr.doc_id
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
            qident(atom_schema),
            qident(atom_table),
            qident(docs_schema),
            qident(docs_table),
            sql.Literal(args.bm25_index_regclass),
            qident(docs_schema),
            qident(docs_table),
        ),
        (
            query.atom_ids,
            query.atom_impacts,
            query.atom_ids,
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


def stream_feature_rows(
    conn: psycopg.Connection[Any],
    *,
    args: argparse.Namespace,
    backend: str,
    doc_ord_map_table: str,
    query: Any,
) -> list[dict[str, Any]]:
    if backend == 'model':
        return query_native_hybrid_feature_rows(
            conn,
            args=args,
            doc_ord_map_table=doc_ord_map_table,
            query=query,
        )
    if backend == 'table':
        return query_table_hybrid_feature_rows(conn, args=args, query=query)
    raise ValueError(f'unsupported semantic backend: {backend}')


def append_unique(out: list[str], docs: list[str], seen: set[str]) -> None:
    for doc_id in docs:
        if doc_id in seen:
            continue
        out.append(doc_id)
        seen.add(doc_id)


def protected_tail_order(
    *,
    base_docs: list[str],
    protect_top_k: int,
    tail_docs: list[str],
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    append_unique(out, base_docs[:protect_top_k], seen)
    append_unique(out, tail_docs, seen)
    append_unique(out, base_docs, seen)
    return out


def signed_power(value: float, gamma: float) -> float:
    if value == 0.0:
        return 0.0
    return math.copysign(abs(value) ** gamma, value)


def max_abs_norm(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = {
        str(row['doc_id']): float(row.get(key) or 0.0)
        for row in rows
    }
    scale = max((abs(value) for value in values.values()), default=0.0)
    if scale <= 0.0:
        return {doc_id: 0.0 for doc_id in values}
    return {
        doc_id: value / scale
        for doc_id, value in values.items()
    }


def m1132_order(
    rows: list[dict[str, Any]],
    *,
    alpha: float,
    gamma: float,
) -> list[dict[str, Any]]:
    lexical_scores = max_abs_norm(rows, 'bm25_score')
    atom_scores = max_abs_norm(rows, 'p1_score')
    row_by_doc = {str(row['doc_id']): row for row in rows}
    scored_docs = []
    for doc_id in sorted(set(lexical_scores) | set(atom_scores)):
        score = (
            lexical_scores.get(doc_id, 0.0)
            + alpha * signed_power(atom_scores.get(doc_id, 0.0), gamma)
        )
        scored_docs.append((doc_id, score))
    return [
        row_by_doc[doc_id]
        for doc_id, _score in sorted(
            scored_docs,
            key=lambda item: (float(item[1]), item[0]),
            reverse=True,
        )
    ]


def order_rows(
    rows: list[dict[str, Any]],
    *,
    alpha: float,
    gamma: float,
    mode: str,
) -> list[dict[str, Any]]:
    if mode == 'native':
        return baseline_order(rows)
    if mode == 'm1132':
        return m1132_order(rows, alpha=alpha, gamma=gamma)
    raise ValueError(f'unsupported order mode: {mode}')


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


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
        'candidate_upper_bound_non_negative': (
            delta['candidate_upper_bound'] >= -1.0e-12
        ),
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
    tail_summary: dict[str, Any],
) -> list[str]:
    if args.eval_root is None:
        return []
    written = []
    for source, summary in (
        (args.baseline_source_label, baseline_summary),
        (args.tail_source_label, tail_summary),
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
                'protect_top_k': args.protect_top_k,
                'query_set': {
                    'query_count': summary['query_count'],
                    'query_ids_sha256': summary['query_ids_sha256'],
                },
                'schema': 'm1142_native_protected_tail_eval_v1',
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
    base_args = stream_args(
        args,
        doc_atom_table=args.base_doc_atom_table,
        index_regclass=args.base_index_regclass,
        query_atoms_jsonl=args.base_query_atoms_jsonl,
        semantic_weight=args.base_semantic_weight,
        bm25_weight=args.base_bm25_weight,
    )
    tail_args = stream_args(
        args,
        doc_atom_table=args.tail_doc_atom_table,
        index_regclass=args.tail_index_regclass,
        query_atoms_jsonl=args.tail_query_atoms_jsonl,
        semantic_weight=args.tail_semantic_weight,
        bm25_weight=args.tail_bm25_weight,
    )
    base_queries = load_query_map(args, args.base_query_atoms_jsonl)
    tail_queries = load_query_map(args, args.tail_query_atoms_jsonl)
    query_ids = sorted(set(base_queries) & set(tail_queries))

    baseline_query_rows = []
    tail_query_rows = []
    candidate_query_rows = []
    feature_row_count = 0
    with psycopg.connect(args.dsn) as conn:
        doc_ord_map_table = prepare_hybrid_doc_ord_map(conn, args=base_args)
        qrels = load_qrels(
            conn,
            schema=args.base_schema,
            dataset=args.dataset,
        )
        for query_id in query_ids:
            if query_id not in qrels:
                continue
            base_rows = stream_feature_rows(
                conn,
                args=base_args,
                backend=args.base_semantic_backend,
                doc_ord_map_table=doc_ord_map_table,
                query=base_queries[query_id],
            )
            tail_rows = stream_feature_rows(
                conn,
                args=tail_args,
                backend=args.tail_semantic_backend,
                doc_ord_map_table=doc_ord_map_table,
                query=tail_queries[query_id],
            )
            feature_row_count += len(base_rows) + len(tail_rows)
            base_docs = [
                row['doc_id']
                for row in order_rows(
                    base_rows,
                    alpha=args.base_profile_alpha,
                    gamma=args.base_profile_gamma,
                    mode=args.base_order_mode,
                )
            ]
            tail_docs = [
                row['doc_id']
                for row in order_rows(
                    tail_rows,
                    alpha=args.tail_profile_alpha,
                    gamma=args.tail_profile_gamma,
                    mode=args.tail_order_mode,
                )
            ]
            candidate_docs = protected_tail_order(
                base_docs=base_docs,
                protect_top_k=args.protect_top_k,
                tail_docs=tail_docs,
            )
            query_qrels = qrels[query_id]
            baseline_query_rows.append({
                'candidate_count': len(base_docs),
                'metrics': metrics_for_query(
                    base_docs,
                    query_qrels,
                    candidate_k=args.k,
                ),
                'query_id': query_id,
            })
            tail_query_rows.append({
                'candidate_count': len(tail_docs),
                'metrics': metrics_for_query(
                    tail_docs,
                    query_qrels,
                    candidate_k=args.k,
                ),
                'query_id': query_id,
            })
            candidate_query_rows.append({
                'candidate_count': len(candidate_docs),
                'metrics': metrics_for_query(
                    candidate_docs,
                    query_qrels,
                    candidate_k=args.k,
                ),
                'query_id': query_id,
            })

    baseline_summary = summarize(baseline_query_rows)
    tail_summary = summarize(tail_query_rows)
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
            'base_bm25_weight': args.base_bm25_weight,
            'base_index_regclass': args.base_index_regclass,
            'base_order_mode': args.base_order_mode,
            'base_profile_alpha': args.base_profile_alpha,
            'base_profile_gamma': args.base_profile_gamma,
            'base_semantic_backend': args.base_semantic_backend,
            'base_semantic_weight': args.base_semantic_weight,
            'bm25_candidate_k': args.bm25_candidate_k,
            'bm25_index_regclass': args.bm25_index_regclass,
            'fusion': args.fusion,
            'k': args.k,
            'protect_top_k': args.protect_top_k,
            'semantic_candidate_k': args.semantic_candidate_k,
            'tail_bm25_weight': args.tail_bm25_weight,
            'tail_index_regclass': args.tail_index_regclass,
            'tail_order_mode': args.tail_order_mode,
            'tail_profile_alpha': args.tail_profile_alpha,
            'tail_profile_gamma': args.tail_profile_gamma,
            'tail_semantic_backend': args.tail_semantic_backend,
            'tail_semantic_weight': args.tail_semantic_weight,
        },
        'created_at_unix': time.time(),
        'dataset': args.dataset,
        'elapsed_seconds': time.monotonic() - started,
        'eval_style_outputs': write_eval_style_outputs(
            args=args,
            baseline_summary=baseline_summary,
            candidate_summary=candidate_summary,
            tail_summary=tail_summary,
        ),
        'feature_row_count': feature_row_count,
        'guard': guard,
        'schema': 'm1142_native_protected_tail_v1',
        'source_label': args.source_label,
        'surface': args.surface,
        'tail': {
            'query_rows': tail_query_rows,
            'summary': tail_summary,
        },
        'tail_source_label': args.tail_source_label,
    }
    output_json = args.output_json or (
        args.output_root / f'{args.dataset}_m1142_native_protected_tail.json'
    )
    output_md = args.output_md or (
        args.output_root / f'{args.dataset}_m1142_native_protected_tail.md'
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
    tail = payload['tail']['summary']
    candidate = payload['candidate']['summary']
    guard = payload['guard']
    lines = [
        '# M1142 Native Protected-Tail Evaluation',
        '',
        f"- Dataset: `{payload['dataset']}`",
        f"- Source: `{payload['source_label']}`",
        f"- Baseline: `{payload['baseline_source_label']}`",
        f"- Tail: `{payload['tail_source_label']}`",
        f"- protect_top_k: `{payload['config']['protect_top_k']}`",
        (
            f"- base order: `{payload['config']['base_order_mode']}` "
            f"alpha={payload['config']['base_profile_alpha']} "
            f"gamma={payload['config']['base_profile_gamma']}"
        ),
        (
            f"- tail order: `{payload['config']['tail_order_mode']}` "
            f"alpha={payload['config']['tail_profile_alpha']} "
            f"gamma={payload['config']['tail_profile_gamma']}"
        ),
        f"- guard status: `{guard['status']}`",
        f"- failed checks: `{guard['failed_checks']}`",
        f"- query_count: `{candidate['query_count']}`",
        '',
        '| Source | CUB | Recall@100 | MAP@100 | NDCG@10 | MRR@20 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        metric_row(payload['baseline_source_label'], baseline),
        metric_row(payload['tail_source_label'], tail),
        metric_row(payload['source_label'], candidate),
        '',
        '## Delta vs Baseline',
        '',
        '| Metric | Delta |',
        '| --- | ---: |',
    ]
    for key, value in guard['macro_delta'].items():
        lines.append(f'| `{key}` | {value:+.6f} |')
    lines.extend([
        '',
        '## Boundary',
        '',
        (
            'This is a native same-query candidate-stream replay. It verifies '
            'the protected-tail composition interface, but only represents the '
            'requested trained route when the base and tail index regclasses '
            'come from those trained checkpoints.'
        ),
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
            'The protected-tail composer survives this native same-query '
            'smoke. Expand to more rows only after confirming the stream '
            'indexes correspond to the intended trained base/tail checkpoints.'
        )
    return (
        'The protected-tail composer does not pass this native same-query '
        'guard. Inspect whether the tail stream is the wrong source or whether '
        'native score/candidate geometry differs from export replay.'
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
