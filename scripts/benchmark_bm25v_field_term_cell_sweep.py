#!/usr/bin/env python3
"""Sweep BM25v field/term stored-cell allocator parameters.

This script is narrower than benchmark_bm25v_pg_readiness_matrix.py. It loads
each PostgreSQL full-store dataset once, computes exact/source-union controls
once per query, then evaluates multiple stored-cell frontier configurations
against the same query/window state.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg

import benchmark_bm25v_pg_readiness_matrix as readiness
from prepare_bm25v_standard_datasets import BEIR_STANDARD_DATASETS


DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-field-term-cell-sweep-q100-current.json',
)
DEFAULT_FIELD_TERM_SHARDS = '32,64,128'
DEFAULT_CELL_TARGET_SIZES = '8,16,32'
DEFAULT_CELL_MAX_PER_SHARD = '8,16'


@dataclass(frozen=True)
class SweepConfig:
    shard_count: int
    cell_target_size: int
    cell_max_per_shard: int

    @property
    def key(self) -> str:
        return (
            f's{self.shard_count}_'
            f'c{self.cell_target_size}_'
            f'm{self.cell_max_per_shard}'
        )


def parse_int_list(value: str) -> list[int]:
    values = [
        int(item.strip())
        for item in value.split(',')
        if item.strip()
    ]
    if not values:
        raise ValueError('expected at least one integer value')
    if any(item <= 0 for item in values):
        raise ValueError('sweep values must be positive integers')
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep BM25v field/term stored-cell parameters.',
    )
    parser.add_argument('--dsn', default=readiness.DEFAULT_DSN)
    parser.add_argument('--schema', default=readiness.DEFAULT_SCHEMA)
    parser.add_argument('--datasets', default=readiness.DEFAULT_DATASETS)
    parser.add_argument('--model', default=readiness.DEFAULT_MODEL)
    parser.add_argument('--docs-limit', type=int, default=5000)
    parser.add_argument('--query-limit', type=int, default=100)
    parser.add_argument('--top-k', type=int, default=readiness.DEFAULT_TOP_K)
    parser.add_argument(
        '--full-corpus-max-docs',
        type=int,
        default=5000,
    )
    parser.add_argument(
        '--field-term-shards',
        default=DEFAULT_FIELD_TERM_SHARDS,
    )
    parser.add_argument(
        '--field-term-cell-target-sizes',
        default=DEFAULT_CELL_TARGET_SIZES,
    )
    parser.add_argument(
        '--field-term-cell-max-per-shard',
        default=DEFAULT_CELL_MAX_PER_SHARD,
    )
    parser.add_argument(
        '--field-term-cell-refinement-iterations',
        type=int,
        default=(
            readiness.DEFAULT_FIELD_TERM_CELL_REFINEMENT_ITERATIONS
        ),
    )
    parser.add_argument(
        '--source-union-initial-multiplier',
        type=float,
        default=readiness.DEFAULT_SOURCE_UNION_INITIAL_MULTIPLIER,
    )
    parser.add_argument(
        '--source-union-max-multiplier',
        type=float,
        default=readiness.DEFAULT_SOURCE_UNION_MAX_MULTIPLIER,
    )
    parser.add_argument(
        '--source-union-growth',
        type=float,
        default=readiness.DEFAULT_SOURCE_UNION_GROWTH,
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def average(values: list[float]) -> float:
    if not values:
        return math.nan
    return sum(values) / float(len(values))


def sweep_configs(args: argparse.Namespace) -> list[SweepConfig]:
    configs: list[SweepConfig] = []
    for shards in parse_int_list(args.field_term_shards):
        for target in parse_int_list(args.field_term_cell_target_sizes):
            for max_per_shard in parse_int_list(
                args.field_term_cell_max_per_shard,
            ):
                configs.append(SweepConfig(shards, target, max_per_shard))
    return configs


def load_context(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    dataset: str,
) -> tuple[readiness.deep.DatasetContext, dict[str, Any]]:
    info = readiness.dataset_row(conn, args.schema, dataset)
    queries, query_source_ids = readiness.selected_queries(
        conn,
        args.schema,
        info['dataset_id'],
        args.query_limit,
        args.top_k,
    )
    qrels = readiness.qrels_for_queries(
        conn,
        args.schema,
        info['dataset_id'],
        list(query_source_ids.values()),
    )
    use_full_corpus = info['documents'] <= args.full_corpus_max_docs
    docs, doc_source_ids = readiness.selected_documents(
        conn,
        args.schema,
        info['dataset_id'],
        readiness.positive_doc_ids(qrels),
        args.docs_limit,
        use_full_corpus,
    )
    context = readiness.build_context(
        dataset,
        args.model,
        docs,
        queries,
        doc_source_ids,
        query_source_ids,
        qrels,
    )
    return context, {
        'profile': readiness.profile_name(dataset),
        'stored_documents': info['documents'],
        'stored_queries': info['queries'],
        'stored_qrels': info['qrels'],
        'documents': len(context.docs),
        'queries': len(context.queries),
        'corpus_mode': 'full_corpus' if use_full_corpus else 'qrels_window',
    }


def config_metadata(
    directory: readiness.FieldTermShardDirectory,
) -> dict[str, Any]:
    metadata = directory.metadata
    return {
        'actual_shard_count': metadata.get('actual_shard_count'),
        'stored_cell_count': metadata.get('stored_cell_count'),
        'largest_shard_size': metadata.get('largest_shard_size'),
        'largest_cell_size': metadata.get('largest_cell_size'),
        'average_shard_size': metadata.get('average_shard_size'),
        'average_cell_size': metadata.get('average_cell_size'),
        'stored_bound_metadata_bytes': (
            metadata.get('stored_bound_metadata_bytes')
        ),
        'stored_cell_metadata_bytes': (
            metadata.get('stored_cell_metadata_bytes')
        ),
    }


def evaluate_config(
    args: argparse.Namespace,
    context: readiness.deep.DatasetContext,
    config: SweepConfig,
    query_state: list[tuple[Any, list[int], dict[int, Any]]],
) -> dict[str, Any]:
    started = time.perf_counter()
    directory = readiness.build_field_term_shard_directory(
        context,
        config.shard_count,
        config.cell_target_size,
        config.cell_max_per_shard,
        args.field_term_cell_refinement_iterations,
        0,
    )
    rows: dict[str, list[dict[str, Any]]] = {}
    runtime_rows: list[dict[str, Any]] = []
    variant = 'bm25v_field_term_stored_cell_frontier'

    for query, exact_ids, hits_by_doc_id in query_state:
        ranked, runtime = readiness.rank_field_term_stored_cell_frontier(
            directory,
            query,
            hits_by_doc_id,
            exact_ids,
            args,
        )
        runtime_rows.append(runtime)
        readiness.add_variant_metrics(
            rows,
            variant,
            context,
            query,
            ranked,
            exact_ids,
        )

    summary = readiness.summarize_variant(rows.get(variant, []))
    summary['runtime'] = readiness.summarize_runtime(runtime_rows)
    summary['directory'] = config_metadata(directory)
    summary['elapsed_ms'] = (time.perf_counter() - started) * 1000.0
    return summary


def evaluate_dataset(
    conn: psycopg.Connection[Any],
    args: argparse.Namespace,
    dataset: str,
    configs: list[SweepConfig],
) -> dict[str, Any]:
    started = time.perf_counter()
    print(
        json.dumps({
            'event': 'dataset_start',
            'dataset': dataset,
            'query_limit': args.query_limit,
            'docs_limit': args.docs_limit,
            'configs': len(configs),
        }),
        flush=True,
    )
    context, dataset_meta = load_context(conn, args, dataset)
    source_rows: dict[str, list[dict[str, Any]]] = {}
    source_runtime_rows: list[dict[str, Any]] = []
    query_state: list[tuple[Any, list[int], dict[int, Any]]] = []

    for query in context.queries:
        exact_ids, hits_by_doc_id, _exact_ms = readiness.deep.exact_rank_map(
            context,
            query,
            args.top_k,
        )
        query_state.append((query, exact_ids, hits_by_doc_id))
        source_ids, source_runtime = readiness.rank_source_union_exact(
            hits_by_doc_id,
            exact_ids,
            args,
        )
        source_runtime_rows.append(source_runtime)
        readiness.add_variant_metrics(
            source_rows,
            'bm25v_source_union_exact',
            context,
            query,
            source_ids,
            exact_ids,
        )

    source_summary = readiness.summarize_variant(
        source_rows.get('bm25v_source_union_exact', []),
    )
    source_summary['runtime'] = readiness.summarize_runtime(
        source_runtime_rows,
    )

    config_results: dict[str, Any] = {}
    for config in configs:
        config_results[config.key] = {
            'shard_count': config.shard_count,
            'cell_target_size': config.cell_target_size,
            'cell_max_per_shard': config.cell_max_per_shard,
            'summary': evaluate_config(args, context, config, query_state),
        }

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(
        json.dumps({
            'event': 'dataset_done',
            'dataset': dataset,
            'documents': len(context.docs),
            'queries': len(context.queries),
            'elapsed_ms': elapsed_ms,
        }),
        flush=True,
    )
    return {
        'dataset': dataset,
        **dataset_meta,
        'elapsed_ms': elapsed_ms,
        'source_union': source_summary,
        'configs': config_results,
    }


def cross_summary(results: dict[str, Any]) -> dict[str, Any]:
    config_keys = sorted({
        config_key
        for result in results.values()
        for config_key in result['configs']
    })
    source_rows = [
        result['source_union']
        for result in results.values()
    ]
    source_runtime = [
        row.get('runtime', {})
        for row in source_rows
        if isinstance(row.get('runtime'), dict)
    ]
    summary: dict[str, Any] = {
        'source_union': {
            'present_qrels': {
                metric: average([
                    float(row['present_qrels'][metric])
                    for row in source_rows
                ])
                for metric in readiness.METRICS
            },
            'overlap_vs_exact_hybrid': average([
                float(row['overlap_vs_exact_hybrid'])
                for row in source_rows
            ]),
            'runtime': readiness.summarize_runtime(source_runtime),
        },
        'configs': {},
    }
    source_candidates = (
        summary['source_union']['runtime'].get('candidate_count')
    )

    for config_key in config_keys:
        rows = [
            result['configs'][config_key]['summary']
            for result in results.values()
            if config_key in result['configs']
        ]
        runtime = [
            row.get('runtime', {})
            for row in rows
            if isinstance(row.get('runtime'), dict)
        ]
        directories = [
            row.get('directory', {})
            for row in rows
            if isinstance(row.get('directory'), dict)
        ]
        candidate_count = average([
            float(row.get('candidate_count'))
            for row in runtime
            if row.get('candidate_count') is not None
        ])
        promotion_ratio = (
            candidate_count / float(source_candidates)
            if source_candidates and not math.isnan(candidate_count)
            else math.nan
        )
        summary['configs'][config_key] = {
            'present_qrels': {
                metric: average([
                    float(row['present_qrels'][metric])
                    for row in rows
                ])
                for metric in readiness.METRICS
            },
            'overlap_vs_exact_hybrid': average([
                float(row['overlap_vs_exact_hybrid'])
                for row in rows
            ]),
            'runtime': readiness.summarize_runtime(runtime),
            'directory': {
                key: average([
                    float(directory[key])
                    for directory in directories
                    if directory.get(key) is not None
                ])
                for key in (
                    'actual_shard_count',
                    'stored_cell_count',
                    'largest_shard_size',
                    'largest_cell_size',
                    'average_shard_size',
                    'average_cell_size',
                    'stored_bound_metadata_bytes',
                    'stored_cell_metadata_bytes',
                )
            },
            'candidate_to_source_union_ratio': promotion_ratio,
            'promotion_candidate': (
                promotion_ratio <= 0.90 and
                average([
                    float(row['overlap_vs_exact_hybrid'])
                    for row in rows
                ]) >= 0.999999
            ),
        }
    return summary


def best_config(summary: dict[str, Any]) -> dict[str, Any] | None:
    candidates: list[tuple[float, str, dict[str, Any]]] = []
    source_recall = (
        summary['source_union']['present_qrels'].get('recall@100')
    )
    for key, row in summary['configs'].items():
        recall = row['present_qrels'].get('recall@100')
        overlap = row.get('overlap_vs_exact_hybrid')
        runtime = row.get('runtime') or {}
        candidate_count = runtime.get('candidate_count')
        if (
            recall is None or
            source_recall is None or
            overlap is None or
            candidate_count is None
        ):
            continue
        if float(overlap) < 0.999999:
            continue
        if float(recall) + 1e-12 < float(source_recall):
            continue
        candidates.append((float(candidate_count), key, row))
    if not candidates:
        return None
    candidate_count, key, row = min(candidates, key=lambda item: item[0])
    return {
        'key': key,
        'candidate_count': candidate_count,
        'summary': row,
    }


def main() -> None:
    args = parse_args()
    datasets = readiness.split_csv(args.datasets)
    configs = sweep_configs(args)
    with psycopg.connect(args.dsn) as conn:
        with tempfile.TemporaryDirectory(prefix='bm25v-cell-sweep-'):
            results = {
                dataset: evaluate_dataset(conn, args, dataset, configs)
                for dataset in datasets
            }
    summary = cross_summary(results)
    output = {
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'dsn': args.dsn,
        'schema': args.schema,
        'datasets': datasets,
        'model': args.model,
        'docs_limit': args.docs_limit,
        'query_limit': args.query_limit,
        'top_k': args.top_k,
        'full_corpus_max_docs': args.full_corpus_max_docs,
        'field_term_shards': parse_int_list(args.field_term_shards),
        'field_term_cell_target_sizes': parse_int_list(
            args.field_term_cell_target_sizes,
        ),
        'field_term_cell_max_per_shard': parse_int_list(
            args.field_term_cell_max_per_shard,
        ),
        'field_term_cell_refinement_iterations': (
            args.field_term_cell_refinement_iterations
        ),
        'summary': summary,
        'best_config': best_config(summary),
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
