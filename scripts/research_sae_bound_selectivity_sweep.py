#!/usr/bin/env python3

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from research_sae_common import write_json
from research_sae_packed_microblock_benchmark import (
    DEFAULT_DATASETS,
    dataset_paths,
)
from research_sae_resident_generation_benchmark import (
    create_generation_table,
    export_payload,
    load_generation,
    query_resident,
)
from test_research_sae_block_max_pg_generation import register_function
from test_research_sae_block_max_pg_readonly import TempPostgres


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sweep read-only SAE block-bound selectivity.',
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
        default=Path('results/sae/phase40/bound-selectivity'),
    )
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--layouts', default='sae_overlap_greedy,sae_signature')
    parser.add_argument('--micro-block-sizes', default='1,2,4')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--max-queries', type=int, default=0)
    parser.add_argument(
        '--schema',
        default='sae_research_bound_selectivity',
    )
    parser.add_argument('--library', type=Path)
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--temp-postgres', action='store_true')
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def parse_csv_int(value: str) -> list[int]:
    return [int(item) for item in parse_csv(value)]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * ratio))
    return ordered[index]


def query_ids(summary: dict[str, Any], max_queries: int) -> list[str]:
    values = list(summary['expected_doc_ords'])
    if max_queries > 0:
        return values[:max_queries]
    return values


def run_config(
    conn: psycopg.Connection,
    args: argparse.Namespace,
    repo_root: Path,
    dataset: str,
    layout: str,
    micro_block_size: int,
) -> dict[str, Any]:
    paths = dataset_paths(
        data_root=args.data_root,
        dataset=dataset,
        run_name=args.run_name,
    )
    config_id = f'{dataset}-{layout}-mb{micro_block_size}'
    config_dir = args.output_dir / dataset / layout / f'mb{micro_block_size}'
    config_dir.mkdir(parents=True, exist_ok=True)
    payload_path = config_dir / 'generation.bin'
    summary_path = config_dir / 'generation_summary.json'
    summary, export_elapsed = export_payload(
        repo_root=repo_root,
        dataset=config_id,
        paths=paths,
        payload_path=payload_path,
        summary_path=summary_path,
        top_k=args.top_k,
        layout=layout,
        micro_block_size=micro_block_size,
        score_mode=args.score_mode,
    )
    generation_id = config_id
    generation = payload_path.read_bytes()
    load_elapsed = load_generation(
        conn,
        args.schema,
        generation_id=generation_id,
        generation=generation,
        metadata={
            'dataset': dataset,
            'layout': layout,
            'micro_block_size': micro_block_size,
            'score_mode': args.score_mode,
            'top_k': args.top_k,
            'phase': '4.1',
        },
    )

    exact = 0
    query_times: list[float] = []
    opened_docs: list[float] = []
    decoded_postings: list[float] = []
    doc_count = float(summary['index']['documents'])
    for query_id in query_ids(summary, args.max_queries):
        expected = summary['expected_doc_ords'][query_id]
        actual, diagnostics, elapsed = query_resident(
            conn,
            args.schema,
            generation_id=generation_id,
            query_id=query_id,
            summary=summary,
        )
        if actual == expected:
            exact += 1
        query_times.append(elapsed)
        opened_docs.append(float(diagnostics['opened_docs']))
        decoded_postings.append(float(diagnostics['decoded_postings']))

    queries = len(query_times)
    mean_opened_docs = mean(opened_docs)
    return {
        'dataset': dataset,
        'layout': layout,
        'micro_block_size': micro_block_size,
        'queries': queries,
        'exact_matches': exact,
        'documents': int(doc_count),
        'payload_bytes': len(generation),
        'timings_seconds': {
            'export': export_elapsed,
            'load': load_elapsed,
            'query_mean': mean(query_times),
        },
        'selectivity': {
            'opened_docs_mean': mean_opened_docs,
            'opened_docs_p95': percentile(opened_docs, 0.95),
            'opened_doc_ratio_mean': (
                mean_opened_docs / doc_count if doc_count else 0.0
            ),
            'decoded_postings_mean': mean(decoded_postings),
        },
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Block-Bound Selectivity Sweep',
        '',
        'This sweep keeps the resident read-only PostgreSQL path fixed and '
        'changes only the physical block layout parameters.',
        '',
        '| Dataset | Layout | Micro block | Exact | Query ms | '
        'Opened docs | Opened ratio | P95 opened | Payload KB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['results']:
        timing = row['timings_seconds']
        selectivity = row['selectivity']
        lines.append(
            f"| `{row['dataset']}` | `{row['layout']}` | "
            f"{row['micro_block_size']} | "
            f"{row['exact_matches']}/{row['queries']} | "
            f"{timing['query_mean'] * 1000.0:.3f} | "
            f"{selectivity['opened_docs_mean']:.2f} | "
            f"{selectivity['opened_doc_ratio_mean']:.3f} | "
            f"{selectivity['opened_docs_p95']:.2f} | "
            f"{row['payload_bytes'] / 1024.0:.1f} |"
        )
    lines.extend([
        '',
        'Lower opened ratio is better as long as exactness stays unchanged.',
        'This is a layout and bound-quality signal, not a ranking-quality '
        'benchmark.',
    ])
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_sweep(args: argparse.Namespace, dsn: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    library = args.library or repo_root / 'psql_bm25s.dylib'
    if not library.exists():
        raise SystemExit(f'extension library does not exist: {library}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    layouts = parse_csv(args.layouts)
    micro_block_sizes = parse_csv_int(args.micro_block_sizes)
    results: list[dict[str, Any]] = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        register_function(conn, args.schema, library.resolve())
        create_generation_table(conn, args.schema)
        conn.execute(
            sql.SQL('SET search_path TO {}, pg_temp').format(
                sql.Identifier(args.schema),
            )
        )
        for dataset in args.datasets:
            for layout in layouts:
                for micro_block_size in micro_block_sizes:
                    print(
                        f'[{dataset}] layout={layout} '
                        f'micro_block_size={micro_block_size}',
                        flush=True,
                    )
                    row = run_config(
                        conn,
                        args,
                        repo_root,
                        dataset,
                        layout,
                        micro_block_size,
                    )
                    results.append(row)
                    payload = {
                        'config': {
                            'data_root': str(args.data_root),
                            'datasets': args.datasets,
                            'run_name': args.run_name,
                            'top_k': args.top_k,
                            'layouts': layouts,
                            'micro_block_sizes': micro_block_sizes,
                            'score_mode': args.score_mode,
                            'max_queries': args.max_queries,
                        },
                        'results': results,
                    }
                    write_json(args.output_dir / 'selectivity_sweep.json', payload)
                    render_markdown(payload, args.output_dir / 'summary.md')


def main() -> int:
    args = parse_args()
    if args.temp_postgres:
        with tempfile.TemporaryDirectory(prefix='sae_bound_sweep_pg_') as tmp:
            temp_pg = TempPostgres(Path(tmp))
            try:
                temp_pg.start()
                run_sweep(args, temp_pg.dsn)
            finally:
                temp_pg.stop()
    else:
        run_sweep(args, args.dsn)
    print(f'wrote SAE bound selectivity sweep -> {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
