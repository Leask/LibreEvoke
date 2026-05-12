#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from research_sae_common import read_json, write_json


READER_VALUE_RE = re.compile(r'([a-z_]+)=([0-9.]+)')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the Phase 2.5 SAE block-max C-reader benchmark.',
    )
    parser.add_argument('--dsn', default='dbname=postgres')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('results/sae/phase25/current'),
    )
    parser.add_argument('--documents', type=int, default=180)
    parser.add_argument('--queries', type=int, default=12)
    parser.add_argument('--embedding-dim', type=int, default=48)
    parser.add_argument('--clusters', type=int, default=12)
    parser.add_argument('--latent-dims', type=int, default=128)
    parser.add_argument('--active-dims', type=int, default=12)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--block-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=23)
    return parser.parse_args()


def run_command(args: list[str], *, cwd: Path) -> tuple[str, float]:
    started = time.perf_counter()
    result = subprocess.run(
        args,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=True,
    )
    elapsed = time.perf_counter() - started
    if result.stderr:
        print(result.stderr, end='', file=sys.stderr)
    if result.stdout:
        print(result.stdout, end='')
    return result.stdout, elapsed


def parse_reader_output(output: str) -> dict[str, float | int]:
    values: dict[str, float | int] = {}
    for key, raw_value in READER_VALUE_RE.findall(output):
        value = float(raw_value)
        if value.is_integer():
            values[key] = int(value)
        else:
            values[key] = value
    return values


def serializable_config(args: argparse.Namespace) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            output[key] = str(value)
        else:
            output[key] = value
    return output


def render_markdown(payload: dict[str, Any], output_path: Path) -> None:
    reader = payload['c_reader']
    sql_summary = payload['sql_sidecar']['summary']
    index = payload['payload']['index']
    timings = payload['timings_seconds']
    lines = [
        '# SAE Block-Max Phase 2.5 Benchmark',
        '',
        'This benchmark validates the range-lookup C reader against a larger '
        'synthetic SAE payload and the SQL sidecar.',
        '',
        '## Parity',
        '',
        f"- SQL exact matches: `{sql_summary['sql_exact_matches']}/"
        f"{sql_summary['queries']}`",
        f"- Python exact matches: `{sql_summary['python_exact_matches']}/"
        f"{sql_summary['queries']}`",
        f"- C exact matches: `{reader['exact_matches']}/"
        f"{reader['queries']}`",
        '',
        '## C Reader Traversal',
        '',
        f"- Mean opened blocks: `{reader['mean_opened_blocks']}`",
        f"- Mean opened docs: `{reader['mean_opened_docs']}`",
        f"- Mean scored docs: `{reader['mean_scored_docs']}`",
        f"- Mean decoded postings: `{reader['mean_decoded_postings']}`",
        f"- C reader wall time seconds: "
        f"`{timings['c_reader']:.6f}`",
        '',
        '## Payload Shape',
        '',
    ]
    for key, value in index.items():
        lines.append(f'- {key}: `{value}`')
    lines.extend([
        '',
        '## Timings',
        '',
    ])
    for key, value in timings.items():
        lines.append(f'- {key}: `{value:.6f}` seconds')
    lines.append('')
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = args.output_dir
    data_dir = output_dir / 'sae_smoke'
    sql_dir = output_dir / 'sql_sidecar'
    payload_path = output_dir / 'payload.bin'
    payload_summary = output_dir / 'payload_summary.json'
    reader_path = output_dir / 'research_sae_block_max_reader'
    output_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    _, timings['sae_smoke'] = run_command(
        [
            sys.executable,
            str(repo_root / 'scripts' / 'research_sae_smoke.py'),
            '--output-dir',
            str(data_dir),
            '--documents',
            str(args.documents),
            '--queries',
            str(args.queries),
            '--embedding-dim',
            str(args.embedding_dim),
            '--clusters',
            str(args.clusters),
            '--latent-dims',
            str(args.latent_dims),
            '--active-dims',
            str(args.active_dims),
            '--epochs',
            str(args.epochs),
            '--seed',
            str(args.seed),
        ],
        cwd=repo_root,
    )
    _, timings['sql_sidecar'] = run_command(
        [
            sys.executable,
            str(repo_root / 'scripts' / 'research_sae_block_max_sql_sidecar.py'),
            '--dsn',
            args.dsn,
            '--schema',
            'sae_research_block_max_phase25',
            '--run-id',
            'phase25',
            '--documents',
            str(data_dir / 'data' / 'documents.jsonl'),
            '--queries',
            str(data_dir / 'data' / 'queries.jsonl'),
            '--doc-latents',
            str(data_dir / 'run' / 'doc_latents.jsonl'),
            '--query-latents',
            str(data_dir / 'run' / 'query_latents.jsonl'),
            '--output-dir',
            str(sql_dir),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            str(args.top_k),
            '--layout',
            'sae_tree',
            '--block-size',
            str(args.block_size),
            '--reset',
        ],
        cwd=repo_root,
    )
    _, timings['payload_export'] = run_command(
        [
            sys.executable,
            str(repo_root / 'scripts' / 'research_sae_block_max_export_payload.py'),
            '--run-id',
            'phase25',
            '--documents',
            str(data_dir / 'data' / 'documents.jsonl'),
            '--queries',
            str(data_dir / 'data' / 'queries.jsonl'),
            '--doc-latents',
            str(data_dir / 'run' / 'doc_latents.jsonl'),
            '--query-latents',
            str(data_dir / 'run' / 'query_latents.jsonl'),
            '--payload',
            str(payload_path),
            '--summary',
            str(payload_summary),
            '--score-mode',
            'normalized_idf_dot',
            '--top-k',
            str(args.top_k),
            '--layout',
            'sae_tree',
            '--block-size',
            str(args.block_size),
        ],
        cwd=repo_root,
    )
    _, timings['c_compile'] = run_command(
        [
            'cc',
            '-std=c11',
            '-O2',
            '-Wall',
            '-Wextra',
            '-Wpedantic',
            str(repo_root / 'tests' / 'research_sae_block_max_reader.c'),
            '-o',
            str(reader_path),
        ],
        cwd=repo_root,
    )
    reader_stdout, timings['c_reader'] = run_command(
        [str(reader_path), str(payload_path)],
        cwd=repo_root,
    )

    sql_metrics = read_json(
        sql_dir / 'block_max_sql_sidecar_metrics.json'
    )
    payload_metrics = read_json(payload_summary)
    c_reader = parse_reader_output(reader_stdout)
    expected_queries = int(payload_metrics['queries'])
    if c_reader.get('exact_matches') != expected_queries:
        raise SystemExit(f'C reader parity failed: {c_reader}')
    if (
        sql_metrics['summary']['sql_exact_matches']
        != sql_metrics['summary']['queries']
    ):
        raise SystemExit(f"SQL parity failed: {sql_metrics['summary']}")

    metrics = {
        'config': serializable_config(args),
        'payload': payload_metrics,
        'sql_sidecar': {
            'summary': sql_metrics['summary'],
            'rankings': sql_metrics['rankings'],
        },
        'c_reader': c_reader,
        'timings_seconds': timings,
    }
    write_json(output_dir / 'phase25_benchmark_metrics.json', metrics)
    render_markdown(metrics, output_dir / 'summary.md')
    print(f'wrote Phase 2.5 benchmark -> {output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
