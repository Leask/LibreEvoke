#!/usr/bin/env python3
"""Evaluate a P2 model-backed index through its product query API."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import psycopg
from psycopg import sql


DEFAULT_DSN = 'dbname=postgres'
DEFAULT_BASE_SCHEMA = 'ii42_beir15'


@dataclass(frozen=True)
class QueryAtoms:
    query_id: str
    text: str
    atom_ids: list[int]
    atom_impacts: list[float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--index-regclass', required=True)
    parser.add_argument('--query-atoms-jsonl', required=True, type=Path)
    parser.add_argument(
        '--native-text-query',
        action='store_true',
        help='Compile query text inside PostgreSQL before native lookup.',
    )
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--warmup-queries', type=int, default=10)
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f'{path}:{line_no}: expected an object row')
            yield line_no, value


def load_queries(
    path: Path,
    *,
    require_text: bool = False,
) -> list[QueryAtoms]:
    queries: list[QueryAtoms] = []
    seen: set[str] = set()
    for line_no, row in read_jsonl(path):
        query_id = row.get('id')
        text = row.get('text')
        atom_ids = row.get('atom_ids')
        impacts = row.get('atom_impacts')
        if not isinstance(query_id, str) or not query_id:
            raise ValueError(f'{path}:{line_no}: missing query id')
        if require_text and (not isinstance(text, str) or not text):
            raise ValueError(f'{path}:{line_no}: missing query text')
        if query_id in seen:
            raise ValueError(f'{path}:{line_no}: duplicate query id {query_id}')
        if require_text and atom_ids is None and impacts is None:
            normalized_ids: list[int] = []
            normalized_impacts: list[float] = []
        else:
            if not isinstance(atom_ids, list) or not atom_ids:
                raise ValueError(
                    f'{path}:{line_no}: atom_ids must be non-empty',
                )
            if not isinstance(impacts, list) or len(impacts) != len(atom_ids):
                raise ValueError(
                    f'{path}:{line_no}: atom payload length mismatch',
                )
            normalized_ids = [int(value) for value in atom_ids]
            normalized_impacts = [float(value) for value in impacts]
            if normalized_ids != sorted(set(normalized_ids)):
                raise ValueError(
                    f'{path}:{line_no}: atom_ids must be sorted/unique',
                )
            if any(
                value < 0.0 or not math.isfinite(value)
                for value in normalized_impacts
            ):
                raise ValueError(f'{path}:{line_no}: invalid atom impact')
        seen.add(query_id)
        queries.append(
            QueryAtoms(
                query_id=query_id,
                text=text if isinstance(text, str) else '',
                atom_ids=normalized_ids,
                atom_impacts=normalized_impacts,
            ),
        )
    if not queries:
        raise ValueError(f'{path}: no query rows')
    return queries


def load_qrels(
    conn: psycopg.Connection[Any],
    *,
    base_schema: str,
    dataset: str,
) -> dict[str, dict[str, float]]:
    rows = conn.execute(
        sql.SQL("""
            SELECT query_id, doc_id, score
            FROM {}.qrels
            WHERE dataset = %s
              AND score > 0
        """).format(sql.Identifier(base_schema)),
        (dataset,),
    ).fetchall()
    qrels: dict[str, dict[str, float]] = {}
    for query_id, doc_id, score in rows:
        qrels.setdefault(str(query_id), {})[str(doc_id)] = float(score)
    if not qrels:
        raise ValueError(f'no positive qrels for dataset {dataset}')
    return qrels


def dcg(relevance: list[float]) -> float:
    return sum(
        (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1)
        for rank, rel in enumerate(relevance, start=1)
    )


def metrics_for_query(
    ranked_docs: list[str],
    qrels: dict[str, float],
    *,
    candidate_k: int,
) -> dict[str, float]:
    relevance = [qrels.get(doc_id, 0.0) for doc_id in ranked_docs[:10]]
    ideal = dcg(sorted(qrels.values(), reverse=True)[:10])
    ndcg = dcg(relevance) / ideal if ideal > 0.0 else 0.0

    relevant_count = len(qrels)
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_docs[:100], start=1):
        if doc_id in qrels:
            hits += 1
            precision_sum += hits / rank
    average_precision = precision_sum / relevant_count
    recall = hits / relevant_count

    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(ranked_docs[:20], start=1):
        if doc_id in qrels:
            reciprocal_rank = 1.0 / rank
            break

    candidate_hits = sum(
        doc_id in qrels for doc_id in ranked_docs[:candidate_k]
    )
    return {
        'candidate_upper_bound': candidate_hits / relevant_count,
        'map_at_100': average_precision,
        'mrr_at_20': reciprocal_rank,
        'ndcg_at_10': ndcg,
        'recall_at_100': recall,
    }


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError('percentile requires non-empty values')
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def query_index(
    conn: psycopg.Connection[Any],
    *,
    candidate_k: int,
    index_regclass: str,
    native_text_query: bool,
    query: QueryAtoms,
) -> tuple[list[str], dict[str, int], float]:
    started = time.perf_counter()
    if native_text_query:
        statement = sql.SQL("""
            SELECT
                rank,
                doc_id,
                selected_terms,
                candidate_docs,
                scored_docs,
                generator_entry_visits,
                generator_decoded_postings,
                candidate_postings,
                rerank_binary_steps,
                rerank_slice_hits,
                rerank_score_terms,
                rerank_doc_terms,
                memory_bytes
            FROM ii42_model_query_text_with_ids(
                {}::regclass,
                %s,
                %s
            )
            ORDER BY rank
        """).format(sql.Literal(index_regclass))
        parameters: tuple[Any, ...] = (query.text, candidate_k)
    else:
        statement = sql.SQL("""
            SELECT
                rank,
                doc_id,
                selected_terms,
                candidate_docs,
                scored_docs,
                generator_entry_visits,
                generator_decoded_postings,
                candidate_postings,
                rerank_binary_steps,
                rerank_slice_hits,
                rerank_score_terms,
                rerank_doc_terms,
                memory_bytes
            FROM ii42_model_query_atoms_with_ids(
                {}::regclass,
                %s::int4[],
                %s::real[],
                %s
            )
            ORDER BY rank
        """).format(sql.Literal(index_regclass))
        parameters = (query.atom_ids, query.atom_impacts, candidate_k)
    rows = conn.execute(statement, parameters).fetchall()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if not rows:
        return [], {}, elapsed_ms
    if any(row[1] is None for row in rows):
        raise RuntimeError(
            'active P2 generation does not carry product document ids',
        )
    counter_names = (
        'selected_terms',
        'candidate_docs',
        'scored_docs',
        'generator_entry_visits',
        'generator_decoded_postings',
        'candidate_postings',
        'rerank_binary_steps',
        'rerank_slice_hits',
        'rerank_score_terms',
        'rerank_doc_terms',
        'memory_bytes',
    )
    counters = {
        name: int(value or 0)
        for name, value in zip(counter_names, rows[0][2:])
    }
    return [str(row[1]) for row in rows], counters, elapsed_ms


def summarize_numeric_rows(
    rows: list[dict[str, float]],
) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {
        key: statistics.fmean(row[key] for row in rows if key in row)
        for key in keys
    }


def latency_summary(values: list[float]) -> dict[str, float]:
    return {
        'mean': statistics.fmean(values),
        'p50': percentile(values, 0.50),
        'p95': percentile(values, 0.95),
        'p99': percentile(values, 0.99),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.candidate_k < 100:
        raise ValueError('--candidate-k must be at least 100')
    if args.warmup_queries < 0:
        raise ValueError('--warmup-queries must be non-negative')
    queries = load_queries(
        args.query_atoms_jsonl,
        require_text=args.native_text_query,
    )
    if args.limit_queries > 0:
        queries = queries[:args.limit_queries]

    metric_rows: list[dict[str, float]] = []
    counter_rows: list[dict[str, float]] = []
    latencies: list[float] = []
    per_query: list[dict[str, Any]] = []
    with psycopg.connect(args.dsn) as conn:
        conn.execute(
            'SELECT set_config(%s, %s, false)',
            ('statement_timeout', '0'),
        )
        qrels = load_qrels(
            conn,
            base_schema=args.base_schema,
            dataset=args.dataset,
        )
        missing_qrels = [query.query_id for query in queries if query.query_id not in qrels]
        if missing_qrels:
            raise ValueError(
                f'{len(missing_qrels)} P2 queries are missing qrels; '
                f'first={missing_qrels[0]}',
            )

        warmup_count = min(args.warmup_queries, len(queries))
        for query in queries[:warmup_count]:
            query_index(
                conn,
                candidate_k=args.candidate_k,
                index_regclass=args.index_regclass,
                native_text_query=args.native_text_query,
                query=query,
            )

        for query in queries:
            ranked_docs, counters, elapsed_ms = query_index(
                conn,
                candidate_k=args.candidate_k,
                index_regclass=args.index_regclass,
                native_text_query=args.native_text_query,
                query=query,
            )
            metrics = metrics_for_query(
                ranked_docs,
                qrels[query.query_id],
                candidate_k=args.candidate_k,
            )
            metric_rows.append(metrics)
            counter_rows.append(
                {key: float(value) for key, value in counters.items()},
            )
            latencies.append(elapsed_ms)
            per_query.append(
                {
                    'counters': counters,
                    'latency_ms': elapsed_ms,
                    'metrics': metrics,
                    'query_id': query.query_id,
                    'returned_docs': len(ranked_docs),
                },
            )

        deployment = conn.execute(
            sql.SQL(
                'SELECT ii42_model_deployment_status({}::regclass)'
            ).format(sql.Literal(args.index_regclass)),
        ).fetchone()[0]
        index_options = conn.execute(
            sql.SQL('SELECT ii42_index_model_options({}::regclass)').format(
                sql.Literal(args.index_regclass),
            ),
        ).fetchone()[0]
        index_bytes = int(
            conn.execute(
                sql.SQL('SELECT pg_relation_size({}::regclass)').format(
                    sql.Literal(args.index_regclass),
                ),
            ).fetchone()[0],
        )

    query_digest = hashlib.sha256()
    for query in queries:
        query_digest.update(query.query_id.encode('utf-8'))
        query_digest.update(b'\0')
    return {
        'candidate_k': args.candidate_k,
        'dataset': args.dataset,
        'deployment_status': deployment,
        'index_bytes': index_bytes,
        'index_options': index_options,
        'index_regclass': args.index_regclass,
        'query_mode': (
            'native_text' if args.native_text_query else 'precompiled_atoms'
        ),
        'per_query': per_query,
        'product': 'P2',
        'query_atoms_jsonl': str(args.query_atoms_jsonl),
        'summary': {
            **summarize_numeric_rows(metric_rows),
            'native_counters_mean': summarize_numeric_rows(counter_rows),
            'query_count': len(queries),
            'query_ids_sha256': query_digest.hexdigest(),
            'query_latency_ms': latency_summary(latencies),
        },
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    latency = summary['query_latency_ms']
    counters = summary['native_counters_mean']
    lines = [
        '# P2 Product-Path Evaluation',
        '',
        f"- Dataset: `{payload['dataset']}`",
        f"- Product index: `{payload['index_regclass']}`",
        f"- Queries: `{summary['query_count']}`",
        f"- Candidate depth: `{payload['candidate_k']}`",
        f"- Query mode: `{payload['query_mode']}`",
        '',
        '| Metric | Value |',
        '| --- | ---: |',
    ]
    for key in (
        'ndcg_at_10',
        'map_at_100',
        'recall_at_100',
        'mrr_at_20',
        'candidate_upper_bound',
    ):
        lines.append(f'| `{key}` | {float(summary[key]):.6f} |')
    lines.extend([
        '',
        '## Native Query Efficiency',
        '',
        f"- Mean: `{float(latency['mean']):.3f} ms`",
        f"- p50: `{float(latency['p50']):.3f} ms`",
        f"- p95: `{float(latency['p95']):.3f} ms`",
        f"- p99: `{float(latency['p99']):.3f} ms`",
        f"- Mean candidate docs: `{float(counters['candidate_docs']):.1f}`",
        f"- Mean candidate postings: "
        f"`{float(counters['candidate_postings']):.1f}`",
        f"- Model-only anchor bytes: `{payload['index_bytes']}`",
        '',
        (
            'Latency includes native text compilation and index lookup.'
            if payload['query_mode'] == 'native_text'
            else 'Latency measures native lookup for precompiled query atoms.'
        ),
    ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    payload = evaluate(args)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
