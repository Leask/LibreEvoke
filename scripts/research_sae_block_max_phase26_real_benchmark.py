#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from research_sae_block_max_phase25_benchmark import (
    parse_reader_output,
    run_command,
)
from research_sae_common import read_json, write_json


DEFAULT_DATASETS = ['scifact', 'scidocs']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run Phase 2.6 on prepared real benchmark artifacts.',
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
        default=Path('results/sae/phase26/current'),
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument('--block-size', type=int, default=8)
    parser.add_argument('--layout', default='sae_tree')
    parser.add_argument('--score-mode', default='normalized_idf_dot')
    parser.add_argument('--skip-sql', action='store_true')
    return parser.parse_args()


def dataset_paths(
    *,
    data_root: Path,
    dataset: str,
    run_name: str,
) -> dict[str, Path]:
    dataset_dir = data_root / dataset
    run_dir = dataset_dir / run_name
    paths = {
        'documents': dataset_dir / 'documents.jsonl',
        'queries': dataset_dir / 'queries.jsonl',
        'doc_latents': run_dir / 'doc_latents.jsonl',
        'query_latents': run_dir / 'query_latents.jsonl',
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f'missing prepared artifact files for {dataset}: {missing}'
        )
    return paths


def compile_reader(*, repo_root: Path, output_path: Path) -> float:
    _stdout, elapsed = run_command(
        [
            'cc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Wpedantic',
            str(repo_root / 'tests' / 'research_sae_block_max_reader.c'),
            '-o',
            str(output_path),
        ],
        cwd=repo_root,
    )
    return elapsed


def run_sql_sidecar(
    *,
    repo_root: Path,
    dsn: str,
    dataset: str,
    paths: dict[str, Path],
    output_dir: Path,
    top_k: int,
    layout: str,
    block_size: int,
    score_mode: str,
) -> tuple[dict[str, Any], float]:
    schema = f'sae_research_block_max_phase26_{dataset}'
    _stdout, elapsed = run_command(
        [
            sys.executable,
            str(repo_root / 'scripts' / 'research_sae_block_max_sql_sidecar.py'),
            '--dsn',
            dsn,
            '--schema',
            schema,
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
            '--output-dir',
            str(output_dir),
            '--score-mode',
            score_mode,
            '--top-k',
            str(top_k),
            '--layout',
            layout,
            '--block-size',
            str(block_size),
            '--reset',
        ],
        cwd=repo_root,
    )
    return read_json(output_dir / 'block_max_sql_sidecar_metrics.json'), elapsed


def export_payload(
    *,
    repo_root: Path,
    dataset: str,
    paths: dict[str, Path],
    payload_path: Path,
    summary_path: Path,
    top_k: int,
    layout: str,
    block_size: int,
    score_mode: str,
) -> tuple[dict[str, Any], float]:
    _stdout, elapsed = run_command(
        [
            sys.executable,
            str(repo_root / 'scripts' / 'research_sae_block_max_export_payload.py'),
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
            '--block-size',
            str(block_size),
        ],
        cwd=repo_root,
    )
    return read_json(summary_path), elapsed


def run_reader(
    *,
    repo_root: Path,
    reader_path: Path,
    payload_path: Path,
) -> tuple[dict[str, Any], float]:
    stdout, elapsed = run_command([str(reader_path), str(payload_path)], cwd=repo_root)
    return parse_reader_output(stdout), elapsed


def memory_summary(c_reader: dict[str, Any]) -> dict[str, float | int | None]:
    memory_bytes = c_reader.get('memory_bytes')
    postings = c_reader.get('postings')
    block_entries = c_reader.get('block_entries')
    if not isinstance(memory_bytes, int):
        return {
            'memory_bytes': None,
            'bytes_per_posting': None,
            'bytes_per_block_entry': None,
        }
    return {
        'memory_bytes': memory_bytes,
        'memory_mib': memory_bytes / (1024.0 * 1024.0),
        'bytes_per_posting': (
            memory_bytes / postings
            if isinstance(postings, int) and postings > 0
            else None
        ),
        'bytes_per_block_entry': (
            memory_bytes / block_entries
            if isinstance(block_entries, int) and block_entries > 0
            else None
        ),
    }


def compare_sql_c(
    *,
    sql_metrics: dict[str, Any] | None,
    c_reader: dict[str, Any],
) -> dict[str, Any]:
    if sql_metrics is None:
        return {'available': False}
    summary = sql_metrics['summary']
    keys = [
        ('mean_opened_blocks', 'mean_opened_blocks'),
        ('mean_opened_docs', 'mean_opened_docs'),
        ('mean_scored_docs', 'mean_scored_docs'),
        ('mean_decoded_postings', 'mean_decoded_postings'),
    ]
    deltas = {}
    for sql_key, c_key in keys:
        deltas[sql_key] = float(c_reader[c_key]) - float(summary[sql_key])
    return {
        'available': True,
        'sql_exact_matches': summary['sql_exact_matches'],
        'python_exact_matches': summary['python_exact_matches'],
        'queries': summary['queries'],
        'diagnostic_deltas_c_minus_sql': deltas,
    }


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# SAE Block-Max Phase 2.6 Real Artifact Benchmark',
        '',
        'This benchmark runs the binary C reader on prepared real benchmark '
        'artifacts and compares it with the SQL/Python sidecar when enabled.',
        '',
        '## Results',
        '',
        '| Dataset | Docs | Queries | C exact | SQL exact | Memory MiB | '
        'C seconds | Mean opened docs | Mean decoded postings |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for dataset, result in payload['datasets'].items():
        c_reader = result['c_reader']
        sql_compare = result['sql_compare']
        index = result['payload']['index']
        memory = result['memory']
        sql_exact = (
            f"{sql_compare['sql_exact_matches']}/{sql_compare['queries']}"
            if sql_compare.get('available')
            else 'skipped'
        )
        lines.append(
            f"| `{dataset}` | {index['documents']} | {index['queries']} | "
            f"{c_reader['exact_matches']}/{c_reader['queries']} | "
            f"{sql_exact} | {memory['memory_mib']:.3f} | "
            f"{result['timings_seconds']['c_reader']:.6f} | "
            f"{c_reader['mean_opened_docs']} | "
            f"{c_reader['mean_decoded_postings']} |"
        )
    lines.extend([
        '',
        '## Lookup Complexity',
        '',
        '| Dataset | Mean block-entry visits | Mean binary steps | '
        'Mean posting slice hits |',
        '| --- | ---: | ---: | ---: |',
    ])
    for dataset, result in payload['datasets'].items():
        c_reader = result['c_reader']
        lines.append(
            f"| `{dataset}` | {c_reader['mean_block_entry_visits']} | "
            f"{c_reader['mean_block_entry_binary_steps']} | "
            f"{c_reader['mean_posting_slice_hits']} |"
        )
    lines.extend([
        '',
        '## Phase 3 Cut Line',
        '',
        'The minimum read-only PostgreSQL payload should reuse the C traversal '
        'core after replacing file loading with a PostgreSQL resident '
        'generation pointer and replacing document ids with TIDs.',
        '',
    ])
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = args.output_dir
    reader_path = output_dir / 'research_sae_block_max_reader'
    output_dir.mkdir(parents=True, exist_ok=True)
    compile_elapsed = compile_reader(repo_root=repo_root, output_path=reader_path)
    results: dict[str, Any] = {}

    for dataset in args.datasets:
        started = time.perf_counter()
        paths = dataset_paths(
            data_root=args.data_root,
            dataset=dataset,
            run_name=args.run_name,
        )
        dataset_dir = output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        sql_metrics = None
        sql_elapsed = None
        if not args.skip_sql:
            sql_metrics, sql_elapsed = run_sql_sidecar(
                repo_root=repo_root,
                dsn=args.dsn,
                dataset=dataset,
                paths=paths,
                output_dir=dataset_dir / 'sql_sidecar',
                top_k=args.top_k,
                layout=args.layout,
                block_size=args.block_size,
                score_mode=args.score_mode,
            )
        payload_metrics, payload_elapsed = export_payload(
            repo_root=repo_root,
            dataset=dataset,
            paths=paths,
            payload_path=dataset_dir / 'payload.bin',
            summary_path=dataset_dir / 'payload_summary.json',
            top_k=args.top_k,
            layout=args.layout,
            block_size=args.block_size,
            score_mode=args.score_mode,
        )
        c_reader, reader_elapsed = run_reader(
            repo_root=repo_root,
            reader_path=reader_path,
            payload_path=dataset_dir / 'payload.bin',
        )
        if c_reader.get('exact_matches') != payload_metrics['queries']:
            raise SystemExit(f'C parity failed for {dataset}: {c_reader}')
        sql_compare = compare_sql_c(sql_metrics=sql_metrics, c_reader=c_reader)
        if (
            sql_compare.get('available')
            and sql_compare['sql_exact_matches'] != sql_compare['queries']
        ):
            raise SystemExit(f'SQL parity failed for {dataset}: {sql_compare}')
        results[dataset] = {
            'paths': {key: str(value) for key, value in paths.items()},
            'payload': payload_metrics,
            'sql_compare': sql_compare,
            'c_reader': c_reader,
            'memory': memory_summary(c_reader),
            'timings_seconds': {
                'compile_reader_shared': compile_elapsed,
                'sql_sidecar': sql_elapsed,
                'payload_export': payload_elapsed,
                'c_reader': reader_elapsed,
                'dataset_total': time.perf_counter() - started,
            },
        }

    payload = {
        'config': {
            'data_root': str(args.data_root),
            'datasets': args.datasets,
            'run_name': args.run_name,
            'top_k': args.top_k,
            'block_size': args.block_size,
            'layout': args.layout,
            'score_mode': args.score_mode,
            'skip_sql': args.skip_sql,
        },
        'datasets': results,
    }
    write_json(output_dir / 'phase26_real_benchmark_metrics.json', payload)
    render_markdown(payload, output_dir / 'summary.md')
    print(f'wrote Phase 2.6 real benchmark -> {output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
