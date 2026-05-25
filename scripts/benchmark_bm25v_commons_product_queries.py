#!/usr/bin/env python3
"""Benchmark BM25v product indexes on local Commons-shaped corpora."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg.rows import dict_row


DEFAULT_DSN = 'dbname=bm25v_commons_eval user=leask'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-commons-product-query-current.json'
)
DEFAULT_CORPORA = 'arxiv,pubmed'
WORD_RE = re.compile(r'[a-z0-9][a-z0-9_+-]{1,}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run product BM25v query telemetry on Commons corpora.',
    )
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--schema', default='bm25v_eval')
    parser.add_argument('--corpora', default=DEFAULT_CORPORA)
    parser.add_argument('--query-limit', type=int, default=50)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--query-surface',
        choices=('wrapper', 'source-union'),
        default='wrapper',
    )
    parser.add_argument('--scheduler', default='source_aware_verify')
    parser.add_argument('--initial-multiplier', type=float, default=1.0)
    parser.add_argument('--max-multiplier', type=float, default=64.0)
    parser.add_argument('--growth', type=float, default=2.0)
    parser.add_argument('--bm25-pivot', type=float, default=8.0)
    parser.add_argument('--bm25-weight', type=float, default=1.0)
    parser.add_argument('--vector-weight', type=float, default=32.0)
    parser.add_argument('--title-weight', type=float, default=1.5)
    parser.add_argument('--abstract-weight', type=float, default=1.0)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def query_terms(title: str, abstract: str) -> list[str]:
    text = f'{title} {abstract[:512]}'.lower()
    terms: list[str] = []
    seen: set[str] = set()
    for match in WORD_RE.finditer(text):
        term = match.group(0)
        if len(term) < 3 or term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= 12:
            break
    return terms


def load_queries(
    conn: psycopg.Connection[Any],
    schema: str,
    table_name: str,
    query_limit: int,
) -> list[dict[str, Any]]:
    source_table = sql.Identifier(schema, table_name)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            sql.SQL(
                """
                SELECT bm25v_doc_id, source_id, title, abstract, embedding
                FROM {}
                WHERE title <> '' AND abstract <> ''
                ORDER BY md5(source_id)
                LIMIT %s
                """
            ).format(source_table),
            (query_limit,),
        )
        return [dict(row) for row in cur.fetchall()]


def run_query(
    conn: psycopg.Connection[Any],
    index_name: str,
    row: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    terms = query_terms(str(row['title']), str(row['abstract']))
    if not terms:
        raise ValueError(f'no query terms for {row["source_id"]}')
    started = time.perf_counter()
    with conn.cursor(row_factory=dict_row) as cur:
        if args.query_surface == 'wrapper':
            cur.execute(
                """
                SELECT psql_bm25s_bm25v_explain(
                    %s::regclass,
                    %s::real[],
                    %s::text[],
                    ARRAY['title', 'abstract']::text[],
                    %s::real[],
                    %s::real,
                    %s::real,
                    %s::integer
                ) AS explain
                """,
                (
                    index_name,
                    row['embedding'],
                    terms,
                    [args.title_weight, args.abstract_weight],
                    args.bm25_weight,
                    args.vector_weight,
                    args.top_k,
                ),
            )
            explain = dict(cur.fetchone()['explain'])
        else:
            cur.execute(
                """
                SELECT *
                FROM psql_bm25s_bm25v_index_query_source_union_explain(
                    %s::regclass,
                    %s::real[],
                    %s::text[],
                    ARRAY['title', 'abstract']::text[],
                    %s::real[],
                    %s::real,
                    %s::real,
                    %s::real,
                    %s::integer,
                    %s::real,
                    %s::real,
                    %s::real,
                    %s::text,
                    0::int8
                )
                """,
                (
                    index_name,
                    row['embedding'],
                    terms,
                    [args.title_weight, args.abstract_weight],
                    args.bm25_weight,
                    args.vector_weight,
                    args.bm25_pivot,
                    args.top_k,
                    args.initial_multiplier,
                    args.max_multiplier,
                    args.growth,
                    args.scheduler,
                ),
            )
            explain = dict(cur.fetchone())
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        'source_id': row['source_id'],
        'bm25v_doc_id': row['bm25v_doc_id'],
        'terms': terms,
        'elapsed_ms': elapsed_ms,
        'explain': explain,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    elapsed = [float(row['elapsed_ms']) for row in rows]
    explain_rows = [row['explain'] for row in rows]
    numeric_keys = [
        'vector_source_ms',
        'bm25_source_ms',
        'score_source_setup_ms',
        'adaptive_ms',
        'vector_scanned_rows',
        'bm25_touched_rows',
        'vector_order_count',
        'bm25_order_count',
        'union_candidate_count',
        'exact_rerank_count',
        'payload_pages',
    ]
    summary: dict[str, Any] = {
        'queries': len(rows),
        'elapsed_ms_mean': mean_or_none(elapsed),
        'elapsed_ms_p50': percentile(elapsed, 0.50),
        'elapsed_ms_p95': percentile(elapsed, 0.95),
    }
    for key in numeric_keys:
        values = [
            float(explain[key])
            for explain in explain_rows
            if explain.get(key) is not None
        ]
        summary[f'{key}_mean'] = mean_or_none(values)
    return summary


def benchmark_corpus(
    conn: psycopg.Connection[Any],
    corpus: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    table_name = f'{corpus}_documents'
    index_name = f'{args.schema}.{corpus}_bm25v_product_idx'
    rows = load_queries(conn, args.schema, table_name, args.query_limit)
    queries = [run_query(conn, index_name, row, args) for row in rows]
    return {
        'corpus': corpus,
        'table': f'{args.schema}.{table_name}',
        'index': index_name,
        'summary': summarize(queries),
        'queries': queries,
    }


def main() -> int:
    args = parse_args()
    corpora = [
        corpus.strip()
        for corpus in args.corpora.split(',')
        if corpus.strip()
    ]
    payload: dict[str, Any] = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'dsn': args.dsn,
        'schema': args.schema,
        'query_limit': args.query_limit,
        'top_k': args.top_k,
        'query_surface': args.query_surface,
        'scheduler': args.scheduler,
        'effective_scheduler': (
            'source_aware_verify_scalar_bound'
            if args.query_surface == 'wrapper'
            else args.scheduler
        ),
        'initial_multiplier': args.initial_multiplier,
        'max_multiplier': args.max_multiplier,
        'growth': args.growth,
        'bm25_pivot': args.bm25_pivot,
        'bm25_weight': args.bm25_weight,
        'vector_weight': args.vector_weight,
        'title_weight': args.title_weight,
        'abstract_weight': args.abstract_weight,
        'corpora': [],
        'failures': [],
    }
    with psycopg.connect(args.dsn) as conn:
        for corpus in corpora:
            try:
                payload['corpora'].append(benchmark_corpus(conn, corpus, args))
            except Exception as exc:  # noqa: BLE001 - report all benchmark failures.
                payload['failures'].append({
                    'corpus': corpus,
                    'error': str(exc),
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    print(json.dumps({
        'output': str(args.output),
        'corpora': len(payload['corpora']),
        'failures': len(payload['failures']),
    }, indent=2))
    return 1 if payload['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
