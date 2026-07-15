#!/usr/bin/env python3
"""Evaluate sharded P2.1 generations through native PostgreSQL queries."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import psycopg
from psycopg import sql

from evaluate_p2_product_pg import (
    latency_summary,
    load_qrels,
    metrics_for_query,
    summarize_numeric_rows,
)


DEFAULT_DSN = 'dbname=postgres'
DEFAULT_BASE_SCHEMA = 'ii42_beir15'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dsn', default=DEFAULT_DSN)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--publish-manifest', required=True, type=Path)
    parser.add_argument('--index-regclass', default='')
    parser.add_argument('--base-schema', default=DEFAULT_BASE_SCHEMA)
    parser.add_argument('--candidate-k', type=int, default=1000)
    parser.add_argument('--limit-queries', type=int, default=0)
    parser.add_argument('--warmup-queries', type=int, default=10)
    parser.add_argument('--progress-every', type=int, default=250)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--reference-index-regclass', default='')
    parser.add_argument('--output-json', type=Path)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def load_publish_manifest(
    path: Path,
    *,
    dataset: str,
    allow_partial: bool,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('dataset') != dataset or payload.get('product') != 'P2.1':
        raise ValueError('P2.1 publish manifest identity mismatch')
    generations = payload.get('generations')
    if not isinstance(generations, list) or not generations:
        raise ValueError('P2.1 publish manifest has no generations')
    if any(row.get('planned') is True for row in generations):
        raise ValueError('P2.1 publish manifest contains unpublished shards')
    generation_ids = [str(row['generation_id']) for row in generations]
    if len(generation_ids) != len(set(generation_ids)):
        raise ValueError('P2.1 publish manifest has duplicate generations')
    if not allow_partial and len(generations) != int(
        payload['source_partitions'],
    ):
        raise ValueError('P2.1 publish manifest is partial')
    return payload


def load_queries(
    conn: psycopg.Connection[Any],
    *,
    base_schema: str,
    dataset: str,
    limit: int,
) -> list[dict[str, str]]:
    rows = conn.execute(
        sql.SQL("""
            SELECT query_id, text_content
            FROM {}.queries
            WHERE dataset = %s
            ORDER BY query_id
        """).format(sql.Identifier(base_schema)),
        (dataset,),
    ).fetchall()
    if limit > 0:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f'no queries for dataset {dataset}')
    return [
        {'query_id': str(query_id), 'text': str(text)}
        for query_id, text in rows
    ]


def compile_query(
    conn: psycopg.Connection[Any],
    *,
    index_regclass: str,
    text: str,
) -> tuple[list[int], list[float], float]:
    started = time.perf_counter()
    row = conn.execute(
        'SELECT ii42_model_encode_text_c(%s::regclass, %s)',
        (index_regclass, text),
    ).fetchone()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if row is None or not isinstance(row[0], dict):
        raise RuntimeError('P2.1 native text compiler returned no payload')
    atoms = [int(value) for value in row[0].get('atoms', [])]
    weights = [float(value) for value in row[0].get('weights', [])]
    if not atoms or len(atoms) != len(weights):
        raise RuntimeError('P2.1 native text compiler returned invalid atoms')
    if atoms != sorted(set(atoms)):
        raise RuntimeError('P2.1 native text compiler atoms are not sorted')
    if any(value < 0.0 or not math.isfinite(value) for value in weights):
        raise RuntimeError('P2.1 native text compiler weights are invalid')
    return atoms, weights, elapsed_ms


def query_shards(
    conn: psycopg.Connection[Any],
    *,
    candidate_k: int,
    generation_ids: list[str],
    generation_table: str,
    query_atoms: list[int],
    query_weights: list[float],
) -> tuple[list[tuple[str, float]], dict[str, int], float]:
    started = time.perf_counter()
    rows = conn.execute(
        sql.SQL("""
            WITH shard_results AS MATERIALIZED (
                SELECT
                    shard.shard_ordinal,
                    result.*
                FROM unnest(%s::text[]) WITH ORDINALITY
                    AS shard(generation_id, shard_ordinal)
                CROSS JOIN LATERAL
                    ii42_evidence_atom_query_by_id_with_ids(
                        {}::regclass,
                        shard.generation_id,
                        %s::int4[],
                        %s::real[],
                        %s,
                        NULL::tid[]
                    ) AS result
                WHERE result.doc_id IS NOT NULL
            ),
            shard_stats AS (
                SELECT
                    shard_ordinal,
                    max(selected_terms)::int8 AS selected_terms,
                    max(candidate_docs)::int8 AS candidate_docs,
                    max(scored_docs)::int8 AS scored_docs,
                    max(generator_entry_visits)::int8
                        AS generator_entry_visits,
                    max(generator_decoded_postings)::int8
                        AS generator_decoded_postings,
                    max(candidate_postings)::int8 AS candidate_postings,
                    max(rerank_binary_steps)::int8 AS rerank_binary_steps,
                    max(rerank_slice_hits)::int8 AS rerank_slice_hits,
                    max(rerank_score_terms)::int8 AS rerank_score_terms,
                    max(rerank_doc_terms)::int8 AS rerank_doc_terms,
                    max(memory_bytes)::int8 AS memory_bytes
                FROM shard_results
                GROUP BY shard_ordinal
            ),
            aggregate_stats AS (
                SELECT
                    COALESCE(max(selected_terms), 0)::int8
                        AS selected_terms,
                    COALESCE(sum(candidate_docs), 0)::int8
                        AS candidate_docs,
                    COALESCE(sum(scored_docs), 0)::int8 AS scored_docs,
                    COALESCE(sum(generator_entry_visits), 0)::int8
                        AS generator_entry_visits,
                    COALESCE(sum(generator_decoded_postings), 0)::int8
                        AS generator_decoded_postings,
                    COALESCE(sum(candidate_postings), 0)::int8
                        AS candidate_postings,
                    COALESCE(sum(rerank_binary_steps), 0)::int8
                        AS rerank_binary_steps,
                    COALESCE(sum(rerank_slice_hits), 0)::int8
                        AS rerank_slice_hits,
                    COALESCE(sum(rerank_score_terms), 0)::int8
                        AS rerank_score_terms,
                    COALESCE(sum(rerank_doc_terms), 0)::int8
                        AS rerank_doc_terms,
                    COALESCE(sum(memory_bytes), 0)::int8 AS memory_bytes,
                    count(*)::int8 AS shards_with_results
                FROM shard_stats
            ),
            deduplicated AS (
                SELECT doc_id, max(score)::float8 AS score
                FROM shard_results
                GROUP BY doc_id
            ),
            top_results AS (
                SELECT doc_id, score
                FROM deduplicated
                ORDER BY score DESC, doc_id
                LIMIT %s
            )
            SELECT top_results.doc_id, top_results.score, aggregate_stats.*
            FROM top_results
            CROSS JOIN aggregate_stats
            ORDER BY top_results.score DESC, top_results.doc_id
        """).format(sql.Literal(generation_table)),
        (
            generation_ids,
            query_atoms,
            query_weights,
            candidate_k,
            candidate_k,
        ),
    ).fetchall()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if not rows:
        return [], {}, elapsed_ms
    names = (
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
        'shards_with_results',
    )
    counters = {
        name: int(value or 0)
        for name, value in zip(names, rows[0][2:])
    }
    ranked = [(str(row[0]), float(row[1])) for row in rows]
    return ranked, counters, elapsed_ms


def query_reference(
    conn: psycopg.Connection[Any],
    *,
    candidate_k: int,
    index_regclass: str,
    query_atoms: list[int],
    query_weights: list[float],
) -> list[tuple[str, float]]:
    rows = conn.execute(
        """
        SELECT doc_id, score
        FROM ii42_model_query_atoms_with_ids(
            %s::regclass,
            %s::int4[],
            %s::real[],
            %s
        )
        ORDER BY rank
        """,
        (index_regclass, query_atoms, query_weights, candidate_k),
    ).fetchall()
    return [(str(doc_id), float(score)) for doc_id, score in rows]


def overlap_at(
    left: list[str],
    right: list[str],
    depth: int,
) -> float:
    denominator = min(depth, len(right))
    if denominator <= 0:
        return 1.0 if not left else 0.0
    return len(set(left[:depth]) & set(right[:depth])) / denominator


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload['summary']
    latency = summary['query_latency_ms']
    lines = [
        '# P2.1 Sharded Native Product Evaluation',
        '',
        f"- Dataset: `{payload['dataset']}`",
        f"- Product index: `{payload['index_regclass']}`",
        f"- Generation shards: `{payload['generation_count']}`",
        f"- Queries: `{summary['query_count']}`",
        f"- Candidate depth: `{payload['candidate_k']}`",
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
        '',
        'Latency includes native text compilation, all generation-shard '
        'queries, and global top-k merge.',
    ])
    if 'reference_parity' in summary:
        parity = summary['reference_parity']
        lines.extend([
            '',
            '## Reference Parity',
            '',
            f"- Exact ranking fraction: "
            f"`{float(parity['exact_ranking_fraction']):.6f}`",
            f"- Mean overlap@10: `{float(parity['overlap_at_10']):.6f}`",
            f"- Mean overlap@100: `{float(parity['overlap_at_100']):.6f}`",
            f"- Mean overlap@1000: "
            f"`{float(parity['overlap_at_1000']):.6f}`",
        ])
    return '\n'.join(lines) + '\n'


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.candidate_k < 100:
        raise ValueError('--candidate-k must be at least 100')
    if args.warmup_queries < 0 or args.progress_every <= 0:
        raise ValueError('invalid evaluation query controls')
    publication = load_publish_manifest(
        args.publish_manifest,
        dataset=args.dataset,
        allow_partial=args.allow_partial,
    )
    index_regclass = args.index_regclass or publication['index_regclass']
    generation_table = str(publication['generation_table'])
    generation_ids = [
        str(row['generation_id']) for row in publication['generations']
    ]
    metric_rows: list[dict[str, float]] = []
    counter_rows: list[dict[str, float]] = []
    latencies: list[float] = []
    compile_latencies: list[float] = []
    lookup_latencies: list[float] = []
    parity_rows: list[dict[str, float]] = []
    reference_metrics: list[dict[str, float]] = []
    per_query: list[dict[str, Any]] = []

    with psycopg.connect(args.dsn, prepare_threshold=0) as conn:
        conn.execute('SELECT set_config(%s, %s, false)', (
            'statement_timeout',
            '0',
        ))
        qrels = load_qrels(
            conn,
            base_schema=args.base_schema,
            dataset=args.dataset,
        )
        queries = load_queries(
            conn,
            base_schema=args.base_schema,
            dataset=args.dataset,
            limit=args.limit_queries,
        )
        missing = [
            row['query_id'] for row in queries if row['query_id'] not in qrels
        ]
        if missing:
            raise ValueError(
                f'{len(missing)} P2.1 queries are missing qrels; '
                f'first={missing[0]}',
            )

        warmup_count = min(args.warmup_queries, len(queries))
        for row in queries[:warmup_count]:
            atoms, weights, _compile_ms = compile_query(
                conn,
                index_regclass=index_regclass,
                text=row['text'],
            )
            query_shards(
                conn,
                candidate_k=args.candidate_k,
                generation_ids=generation_ids,
                generation_table=generation_table,
                query_atoms=atoms,
                query_weights=weights,
            )

        for query_index, row in enumerate(queries, start=1):
            atoms, weights, compile_ms = compile_query(
                conn,
                index_regclass=index_regclass,
                text=row['text'],
            )
            ranked, counters, lookup_ms = query_shards(
                conn,
                candidate_k=args.candidate_k,
                generation_ids=generation_ids,
                generation_table=generation_table,
                query_atoms=atoms,
                query_weights=weights,
            )
            ranked_docs = [doc_id for doc_id, _score in ranked]
            metrics = metrics_for_query(
                ranked_docs,
                qrels[row['query_id']],
                candidate_k=args.candidate_k,
            )
            metric_rows.append(metrics)
            counter_rows.append({
                key: float(value) for key, value in counters.items()
            })
            compile_latencies.append(compile_ms)
            lookup_latencies.append(lookup_ms)
            latencies.append(compile_ms + lookup_ms)
            query_payload: dict[str, Any] = {
                'compile_latency_ms': compile_ms,
                'counters': counters,
                'latency_ms': compile_ms + lookup_ms,
                'lookup_latency_ms': lookup_ms,
                'metrics': metrics,
                'query_id': row['query_id'],
                'returned_docs': len(ranked_docs),
            }

            if args.reference_index_regclass:
                reference = query_reference(
                    conn,
                    candidate_k=args.candidate_k,
                    index_regclass=args.reference_index_regclass,
                    query_atoms=atoms,
                    query_weights=weights,
                )
                reference_docs = [doc_id for doc_id, _score in reference]
                reference_metric = metrics_for_query(
                    reference_docs,
                    qrels[row['query_id']],
                    candidate_k=args.candidate_k,
                )
                reference_metrics.append(reference_metric)
                parity = {
                    'exact_ranking': float(ranked_docs == reference_docs),
                    'overlap_at_10': overlap_at(
                        ranked_docs,
                        reference_docs,
                        10,
                    ),
                    'overlap_at_100': overlap_at(
                        ranked_docs,
                        reference_docs,
                        100,
                    ),
                    'overlap_at_1000': overlap_at(
                        ranked_docs,
                        reference_docs,
                        1000,
                    ),
                }
                parity_rows.append(parity)
                query_payload['reference_metrics'] = reference_metric
                query_payload['reference_parity'] = parity
            per_query.append(query_payload)
            if query_index % args.progress_every == 0:
                print(
                    f'[p2.1-eval] dataset={args.dataset} '
                    f'queries={query_index}/{len(queries)}',
                    flush=True,
                )

        deployment = conn.execute(
            'SELECT ii42_model_deployment_status(%s::regclass)',
            (index_regclass,),
        ).fetchone()[0]

    query_digest = hashlib.sha256()
    for row in queries:
        query_digest.update(row['query_id'].encode('utf-8'))
        query_digest.update(b'\0')
    summary: dict[str, Any] = {
        **summarize_numeric_rows(metric_rows),
        'compile_latency_ms': latency_summary(compile_latencies),
        'lookup_latency_ms': latency_summary(lookup_latencies),
        'native_counters_mean': summarize_numeric_rows(counter_rows),
        'query_count': len(queries),
        'query_ids_sha256': query_digest.hexdigest(),
        'query_latency_ms': latency_summary(latencies),
    }
    if parity_rows:
        parity_summary = summarize_numeric_rows(parity_rows)
        parity_summary['exact_ranking_fraction'] = parity_summary.pop(
            'exact_ranking',
        )
        reference_summary = summarize_numeric_rows(reference_metrics)
        parity_summary['metric_delta'] = {
            key: float(summary[key]) - float(reference_summary[key])
            for key in reference_summary
        }
        parity_summary['reference_metrics'] = reference_summary
        summary['reference_parity'] = parity_summary
    return {
        'candidate_k': args.candidate_k,
        'dataset': args.dataset,
        'deployment_status': deployment,
        'generation_count': len(generation_ids),
        'generation_ids': generation_ids,
        'generation_table': generation_table,
        'index_regclass': index_regclass,
        'per_query': per_query,
        'product': 'P2.1',
        'publish_manifest': str(args.publish_manifest.resolve()),
        'query_mode': 'native_text_sharded_generation',
        'reference_index_regclass': args.reference_index_regclass or None,
        'summary': summary,
    }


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
