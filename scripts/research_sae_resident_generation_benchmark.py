#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from research_sae_common import read_json, write_json
from research_sae_packed_microblock_benchmark import (
    DEFAULT_DATASETS,
    dataset_paths,
)
from test_research_sae_block_max_pg_generation import (
    query_dims,
    register_function,
)
from test_research_sae_block_max_pg_readonly import TempPostgres


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Benchmark PostgreSQL-resident SAE packed generations.',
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
        default=Path('results/sae/phase39/resident-generation'),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--micro-block-size', type=int, default=1)
    parser.add_argument('--doc-super-block-size', type=int, default=0)
    parser.add_argument('--layout', default='sae_overlap_greedy')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument(
        '--schema',
        default='sae_research_resident_generation_benchmark',
    )
    parser.add_argument('--library', type=Path)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--temp-postgres', action='store_true')
    return parser.parse_args()


def export_payload(
    *,
    repo_root: Path,
    dataset: str,
    paths: dict[str, Path],
    payload_path: Path,
    summary_path: Path,
    top_k: int,
    layout: str,
    micro_block_size: int,
    doc_super_block_size: int,
    score_mode: str,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            str(
                repo_root
                / 'scripts'
                / 'research_sae_block_max_export_packed_microblock.py'
            ),
            '--run-id',
            dataset,
            '--documents',
            str(paths['documents']),
            '--queries',
            str(paths['queries']),
            '--doc-latents',
            str(paths['doc_latents']),
            '--query-latents',
            str(paths['query_latents']),
            '--payload',
            str(payload_path),
            '--summary',
            str(summary_path),
            '--score-mode',
            score_mode,
            '--top-k',
            str(top_k),
            '--layout',
            layout,
            '--micro-block-size',
            str(micro_block_size),
            '--doc-super-block-size',
            str(doc_super_block_size),
        ],
        cwd=repo_root,
        check=True,
    )
    return read_json(summary_path), time.perf_counter() - started


def create_generation_table(conn: psycopg.Connection, schema: str) -> None:
    conn.execute(
        sql.SQL(
            """
            SELECT {}.psql_bm25s_sae_generation_create_table(%s, %s)
            """
        ).format(sql.Identifier(schema)),
        (schema, 'sae_generations'),
    )


def load_generation(
    conn: psycopg.Connection,
    schema: str,
    *,
    generation_id: str,
    generation: bytes,
    metadata: dict[str, Any],
) -> float:
    started = time.perf_counter()
    conn.execute(
        sql.SQL(
            """
            SELECT {}.psql_bm25s_sae_generation_upsert(
                %s::regclass,
                %s,
                %s,
                %s::jsonb
            )
            """
        ).format(sql.Identifier(schema)),
        (
            f'{schema}.sae_generations',
            generation_id,
            generation,
            write_json_payload(metadata),
        ),
    )
    return time.perf_counter() - started


def write_json_payload(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, sort_keys=True)


def query_resident(
    conn: psycopg.Connection,
    schema: str,
    *,
    generation_id: str,
    query_id: str,
    summary: dict[str, Any],
) -> tuple[list[int], dict[str, Any], float]:
    dims, weights = query_dims(summary, query_id)
    relation_name = f'{schema}.sae_generations'
    started = time.perf_counter()
    rows = conn.execute(
        sql.SQL(
            """
            SELECT
                r.doc_ord,
                r.score,
                r.opened_blocks,
                r.opened_docs,
                r.scored_docs,
                r.block_entry_visits,
                r.block_entry_binary_steps,
                r.posting_slice_hits,
                r.decoded_postings,
                r.memory_bytes
            FROM {}.psql_bm25s_sae_readonly_index_query(
                %s::regclass,
                %s::text,
                %s::int4[],
                %s::real[],
                %s::int4,
                NULL::tid[]
            ) AS r
            ORDER BY r.rank
            """
        ).format(sql.Identifier(schema)),
        (
            relation_name,
            generation_id,
            dims,
            weights,
            int(summary['top_k']),
        ),
    ).fetchall()
    elapsed = time.perf_counter() - started
    if not rows:
        raise AssertionError(f'no rows returned for query {query_id}')
    doc_ords = [int(row[0]) for row in rows]
    diagnostics = {
        'opened_blocks': int(rows[0][2]),
        'opened_docs': int(rows[0][3]),
        'scored_docs': int(rows[0][4]),
        'block_entry_visits': int(rows[0][5]),
        'block_entry_binary_steps': int(rows[0][6]),
        'posting_slice_hits': int(rows[0][7]),
        'decoded_postings': int(rows[0][8]),
        'memory_bytes': int(rows[0][9]),
    }
    return doc_ords, diagnostics, elapsed


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_dataset(
    conn: psycopg.Connection,
    args: argparse.Namespace,
    repo_root: Path,
    dataset: str,
) -> dict[str, Any]:
    paths = dataset_paths(
        data_root=args.data_root,
        dataset=dataset,
        run_name=args.run_name,
    )
    dataset_dir = args.output_dir / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    payload_path = dataset_dir / 'resident_generation.bin'
    summary_path = dataset_dir / 'resident_generation_summary.json'
    summary, export_elapsed = export_payload(
        repo_root=repo_root,
        dataset=dataset,
        paths=paths,
        payload_path=payload_path,
        summary_path=summary_path,
        top_k=args.top_k,
        layout=args.layout,
        micro_block_size=args.micro_block_size,
        doc_super_block_size=args.doc_super_block_size,
        score_mode=args.score_mode,
    )
    generation = payload_path.read_bytes()
    load_elapsed = load_generation(
        conn,
        args.schema,
        generation_id=dataset,
        generation=generation,
        metadata={
            'dataset': dataset,
            'layout': args.layout,
            'micro_block_size': args.micro_block_size,
            'doc_super_block_size': args.doc_super_block_size,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'packed': summary['packed'],
            'index': summary['index'],
        },
    )

    exact_matches = 0
    query_times: list[float] = []
    traces: list[dict[str, Any]] = []
    query_term_counts: list[float] = []
    for query_id, expected in summary['expected_doc_ords'].items():
        actual, diagnostics, elapsed = query_resident(
            conn,
            args.schema,
            generation_id=dataset,
            query_id=query_id,
            summary=summary,
        )
        if actual != expected:
            raise AssertionError(
                f'{dataset} resident mismatch for {query_id}: '
                f'expected={expected[:5]} actual={actual[:5]}'
            )
        exact_matches += 1
        query_times.append(elapsed)
        traces.append(diagnostics)
        query_term_counts.append(
            float(len(summary['query_dimensions'].get(query_id, [])))
        )

    def mean_trace(key: str) -> float:
        return mean([float(trace[key]) for trace in traces])

    return {
        'dataset': dataset,
        'paths': {key: str(value) for key, value in paths.items()},
        'payload': {
            'path': str(payload_path),
            'summary': str(summary_path),
            'bytes': len(generation),
            'packed': summary['packed'],
            'index': summary['index'],
        },
        'exact_matches': exact_matches,
        'queries': len(summary['expected_doc_ords']),
        'timings_seconds': {
            'export': export_elapsed,
            'load': load_elapsed,
            'query_total': sum(query_times),
            'query_mean': mean(query_times),
        },
        'mean_trace': {
            'opened_blocks': mean_trace('opened_blocks'),
            'opened_docs': mean_trace('opened_docs'),
            'scored_docs': mean_trace('scored_docs'),
            'block_entry_visits': mean_trace('block_entry_visits'),
            'block_entry_binary_steps': mean_trace('block_entry_binary_steps'),
            'super_entry_visits': mean_trace('block_entry_binary_steps'),
            'posting_slice_hits': mean_trace('posting_slice_hits'),
            'decoded_postings': mean_trace('decoded_postings'),
            'memory_bytes': mean_trace('memory_bytes'),
            'query_terms': mean(query_term_counts),
        },
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Block-Max Resident Generation Benchmark',
        '',
        'This benchmark stores packed `SBMXM001` generations in a PostgreSQL '
        'table and queries them by id through the read-only index facade.',
        '',
        '| Dataset | Exact | PG mean query ms | Memory bytes | '
        'Payload bytes | Query terms | Super-entry visits | '
        'Block-entry visits | Opened docs | Decoded postings |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | '
        '---: |',
    ]
    for dataset, result in payload['datasets'].items():
        timings = result['timings_seconds']
        trace = result['mean_trace']
        lines.append(
            f"| `{dataset}` | {result['exact_matches']}/{result['queries']} | "
            f"{timings['query_mean'] * 1000.0:.3f} | "
            f"{trace['memory_bytes']:.0f} | "
            f"{result['payload']['bytes']} | "
            f"{trace['query_terms']:.2f} | "
            f"{trace['super_entry_visits']:.2f} | "
            f"{trace['block_entry_visits']:.2f} | "
            f"{trace['opened_docs']:.2f} | "
            f"{trace['decoded_postings']:.2f} |"
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_benchmark(args: argparse.Namespace, dsn: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    library = args.library or repo_root / 'psql_bm25s.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(dsn, autocommit=True) as conn:
        register_function(conn, args.schema, library.resolve())
        create_generation_table(conn, args.schema)
        conn.execute(
            sql.SQL('SET search_path TO {}, pg_temp').format(
                sql.Identifier(args.schema),
            )
        )
        results = {}
        for dataset in args.datasets:
            print(f'[{dataset}] resident generation benchmark', flush=True)
            results[dataset] = run_dataset(conn, args, repo_root, dataset)
            payload = {
                'config': {
                    'data_root': str(args.data_root),
                    'datasets': args.datasets,
                    'run_name': args.run_name,
                    'top_k': args.top_k,
                    'micro_block_size': args.micro_block_size,
                    'doc_super_block_size': args.doc_super_block_size,
                    'layout': args.layout,
                    'score_mode': args.score_mode,
                },
                'datasets': results,
            }
            write_json(args.output_dir / 'resident_generation_metrics.json', payload)
            render_markdown(payload, args.output_dir / 'summary.md')


def main() -> int:
    args = parse_args()
    if args.temp_postgres:
        with tempfile.TemporaryDirectory(prefix='sae_resident_benchmark_pg_') as tmp:
            temp_pg = TempPostgres(Path(tmp))
            try:
                temp_pg.start()
                run_benchmark(args, temp_pg.dsn)
            finally:
                temp_pg.stop()
    else:
        run_benchmark(args, args.dsn)
    print(f'wrote resident generation benchmark -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
