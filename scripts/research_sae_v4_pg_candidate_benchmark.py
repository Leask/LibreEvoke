#!/usr/bin/env python3

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import psycopg
from psycopg import sql

from research_sae_common import read_json, write_json
from research_sae_packed_microblock_benchmark import (
    DEFAULT_DATASETS,
    dataset_paths,
    export_payload,
)
from test_research_sae_block_max_pg_generation import (
    query_dims,
    register_function,
)
from test_research_sae_block_max_pg_readonly import TempPostgres


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Benchmark PostgreSQL read-only SAE v4 impact-head candidate '
            'generation plus doc-vector exact rerank.'
        ),
    )
    parser.add_argument(
        '--data-root',
        type=Path,
        default=Path('/Volumes/Betty/Tmp/psql_bm25s_sae_quality_matrix'),
    )
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--run-name', default='sae_8192_64')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('results/sae/phase412/pg-v4-candidate-rerank'),
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--schema', default='sae_research_pg_v4_candidate')
    parser.add_argument('--library', type=Path)
    parser.add_argument('--temp-postgres', action='store_true')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--micro-block-size', type=int, default=1)
    parser.add_argument('--layout', default='sae_overlap_greedy')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--impact-head-size', type=int, default=32)
    parser.add_argument('--active-dims', type=int, default=12)
    parser.add_argument('--postings-per-dim', type=int, default=32)
    parser.add_argument('--max-queries', type=int, default=0)
    return parser.parse_args()


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def query_ids(summary: dict[str, Any], max_queries: int) -> list[str]:
    rows = list(summary['query_dimensions'])
    return rows[:max_queries] if max_queries > 0 else rows


def overlap_fraction(actual: Sequence[int], expected: Sequence[int]) -> float:
    denom = max(1, min(len(actual), len(expected)))
    return len(set(actual) & set(expected)) / denom


def fetch_candidate_rows(
    conn: psycopg.Connection,
    schema: str,
    query_id: str,
    summary: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[list[tuple], float]:
    dims, weights = query_dims(summary, query_id)
    started = time.perf_counter()
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.rank,
                r.doc_ord,
                r.score,
                r.selected_terms,
                r.candidate_docs,
                r.scored_docs,
                r.generator_entry_visits,
                r.generator_decoded_postings,
                r.candidate_postings,
                r.rerank_binary_steps,
                r.rerank_slice_hits,
                r.rerank_score_terms,
                r.rerank_doc_terms,
                r.memory_bytes
            FROM {}.psql_bm25s_sae_candidate_rerank_generation_by_id(
                'sae_generations'::regclass,
                %s::text,
                %s::int4[],
                %s::real[],
                %s::int4,
                %s::int4,
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (
            f'{args.dataset_id}',
            dims,
            weights,
            args.top_k,
            args.active_dims,
            args.postings_per_dim,
        ),
    ).fetchall()
    return rows, time.perf_counter() - started


def summarize_queries(
    rows_by_query: dict[str, dict[str, Any]],
) -> dict[str, float]:
    return {
        'queries': float(len(rows_by_query)),
        'mean_elapsed_ms': mean([
            row['elapsed_seconds'] * 1000.0
            for row in rows_by_query.values()
        ]),
        'mean_exact_overlap': mean([
            row['exact_overlap']
            for row in rows_by_query.values()
        ]),
        'mean_candidate_docs': mean([
            row['candidate_docs']
            for row in rows_by_query.values()
        ]),
        'mean_scored_docs': mean([
            row['scored_docs']
            for row in rows_by_query.values()
        ]),
        'mean_generator_entry_visits': mean([
            row['generator_entry_visits']
            for row in rows_by_query.values()
        ]),
        'mean_generator_decoded_postings': mean([
            row['generator_decoded_postings']
            for row in rows_by_query.values()
        ]),
        'mean_rerank_doc_terms': mean([
            row['rerank_doc_terms']
            for row in rows_by_query.values()
        ]),
        'mean_memory_bytes': mean([
            row['memory_bytes']
            for row in rows_by_query.values()
        ]),
    }


def run_dataset(
    conn: psycopg.Connection,
    repo_root: Path,
    args: argparse.Namespace,
    dataset: str,
) -> dict[str, Any]:
    dataset_dir = args.output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    paths = dataset_paths(
        data_root=args.data_root,
        dataset=dataset,
        run_name=args.run_name,
    )
    summary, export_elapsed = export_payload(
        repo_root=repo_root,
        dataset=dataset,
        paths=paths,
        payload_path=dataset_dir / 'packed_payload.bin',
        summary_path=dataset_dir / 'packed_payload_summary.json',
        top_k=args.top_k,
        layout=args.layout,
        micro_block_size=args.micro_block_size,
        score_mode=args.score_mode,
        include_doc_vectors=True,
        impact_head_size=args.impact_head_size,
    )
    generation = (dataset_dir / 'packed_payload.bin').read_bytes()
    conn.execute('DROP TABLE IF EXISTS sae_generations')
    conn.execute(
        'CREATE TEMP TABLE sae_generations('
        'generation_id text PRIMARY KEY, generation bytea NOT NULL)'
    )
    conn.execute(
        'INSERT INTO sae_generations(generation_id, generation) '
        'VALUES (%s, %s)',
        (dataset, generation),
    )

    rows_by_query: dict[str, dict[str, Any]] = {}
    original_dataset_id = getattr(args, 'dataset_id', None)
    args.dataset_id = dataset
    try:
        for query_id in query_ids(summary, args.max_queries):
            rows, elapsed = fetch_candidate_rows(
                conn,
                args.schema,
                query_id,
                summary,
                args,
            )
            actual = [int(row[1]) for row in rows]
            expected = [
                int(doc_ord)
                for doc_ord in summary['expected_doc_ords'][query_id]
            ]
            first = rows[0] if rows else None
            rows_by_query[query_id] = {
                'elapsed_seconds': elapsed,
                'result_docs': actual,
                'expected_docs': expected,
                'exact_overlap': overlap_fraction(actual, expected),
                'selected_terms': int(first[3]) if first else 0,
                'candidate_docs': int(first[4]) if first else 0,
                'scored_docs': int(first[5]) if first else 0,
                'generator_entry_visits': int(first[6]) if first else 0,
                'generator_decoded_postings': int(first[7]) if first else 0,
                'candidate_postings': int(first[8]) if first else 0,
                'rerank_binary_steps': int(first[9]) if first else 0,
                'rerank_slice_hits': int(first[10]) if first else 0,
                'rerank_score_terms': int(first[11]) if first else 0,
                'rerank_doc_terms': int(first[12]) if first else 0,
                'memory_bytes': int(first[13]) if first else 0,
            }
    finally:
        if original_dataset_id is None:
            delattr(args, 'dataset_id')
        else:
            args.dataset_id = original_dataset_id

    return {
        'payload': summary,
        'payload_bytes': len(generation),
        'payload_export_seconds': export_elapsed,
        'queries': rows_by_query,
        'summary': summarize_queries(rows_by_query),
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Phase 4.12 PostgreSQL V4 Candidate Rerank',
        '',
        'This benchmark runs the selected v4 impact-head candidate path inside '
        'PostgreSQL through the resident generation by-id API.',
        '',
        '## Configuration',
        '',
    ]
    for key, value in payload['config'].items():
        lines.append(f'- `{key}`: `{value}`')
    lines.extend([
        '',
        '## Results',
        '',
        '| Dataset | Queries | PG ms/query | Exact overlap | Candidates | '
        'Gen visits | Gen decoded | Rerank doc terms | Generation MB | '
        'Memory MB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ])
    for dataset, result in payload['datasets'].items():
        row = result['summary']
        packed = result['payload']['packed']
        lines.append(
            f"| `{dataset}` | {row['queries']:.0f} | "
            f"{row['mean_elapsed_ms']:.3f} | "
            f"{row['mean_exact_overlap']:.4f} | "
            f"{row['mean_candidate_docs']:.1f} | "
            f"{row['mean_generator_entry_visits']:.1f} | "
            f"{row['mean_generator_decoded_postings']:.1f} | "
            f"{row['mean_rerank_doc_terms']:.1f} | "
            f"{packed['generation_bytes'] / 1_000_000.0:.2f} | "
            f"{row['mean_memory_bytes'] / 1_000_000.0:.2f} |"
        )
    lines.extend([
        '',
        '## Interpretation',
        '',
        'This is still a read-only research surface. The important checks are '
        'that PostgreSQL can read v4 payloads, use impact heads for candidate '
        'generation, use doc vectors for rerank, and expose stable diagnostics '
        'for the selected candidate budget.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def run_with_dsn(args: argparse.Namespace, dsn: str) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    library = args.library or repo_root / 'psql_bm25s.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(dsn, autocommit=True) as conn:
        register_function(conn, args.schema, library.resolve())
        datasets = {
            dataset: run_dataset(conn, repo_root, args, dataset)
            for dataset in args.datasets
        }
    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'top_k': args.top_k,
            'layout': args.layout,
            'micro_block_size': args.micro_block_size,
            'score_mode': args.score_mode,
            'impact_head_size': args.impact_head_size,
            'active_dims': args.active_dims,
            'postings_per_dim': args.postings_per_dim,
            'max_queries': args.max_queries,
        },
        'datasets': datasets,
    }
    write_json(args.output_dir / 'pg_v4_candidate_rerank.json', payload)
    render_markdown(payload, args.output_dir / 'summary.md')
    return payload


def main() -> int:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError('--top-k must be positive')
    if args.impact_head_size <= 0:
        raise ValueError('--impact-head-size must be positive')
    if args.active_dims < 0 or args.postings_per_dim < 0:
        raise ValueError('--active-dims and --postings-per-dim must be >= 0')
    if args.max_queries < 0:
        raise ValueError('--max-queries must be non-negative')
    if args.temp_postgres:
        with tempfile.TemporaryDirectory(prefix='sae_pg_v4_candidate_') as tmp:
            temp_pg = TempPostgres(Path(tmp))
            try:
                temp_pg.start()
                run_with_dsn(args, temp_pg.dsn)
            finally:
                temp_pg.stop()
    else:
        run_with_dsn(args, args.dsn)
    print(f'wrote PostgreSQL v4 candidate benchmark -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
