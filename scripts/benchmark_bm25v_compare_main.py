#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import benchmark_bm25v_oracle as oracle


REPO_ROOT = Path(__file__).resolve().parents[1]
POSTGRES_RUNNER = REPO_ROOT / 'scripts' / 'benchmark_bm25v_postgres.py'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/bm25v-main-comparison-current.json'
)
DEFAULT_OUTPUT_DIR = Path('/tmp/psql_bm25s_bm25v_compare')
DEFAULT_DATABASE_PREFIX = 'psql_bm25s_bm25v_cmp'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare BM25v PostgreSQL benchmark output against main.'
    )
    parser.add_argument(
        '--main-ref',
        default='main',
        help='Reference used as the baseline side of the comparison.',
    )
    parser.add_argument(
        '--branch-ref',
        default='HEAD',
        help='Reference used as the candidate side of the comparison.',
    )
    parser.add_argument(
        '--install-command',
        default=None,
        help=(
            'Optional shell command to run inside each ref worktree before '
            'benchmarking, for example: make clean && make install'
        ),
    )
    parser.add_argument(
        '--admin-dsn',
        default=os.environ.get('PSQL_BM25S_BENCH_DSN', 'dbname=postgres'),
        help='PostgreSQL DSN passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--database-prefix',
        default=DEFAULT_DATABASE_PREFIX,
        help='Prefix for isolated per-side benchmark databases.',
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=1000,
        help='Synthetic document count or BEIR document limit.',
    )
    parser.add_argument(
        '--candidate-ks',
        default='10,50',
        help='Comma-separated candidate window sizes.',
    )
    parser.add_argument(
        '--repeats',
        type=int,
        default=3,
        help='Repeated timing runs per query and candidate count.',
    )
    parser.add_argument(
        '--dataset-mode',
        default='synthetic',
        choices=[
            'synthetic',
            'beir',
            'sql-slice',
            'fixture-jsonl',
            'vector-source',
        ],
        help='Dataset mode passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--fixture-docs',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'docs.jsonl',
        help='Document fixture JSONL used when --dataset-mode=fixture-jsonl.',
    )
    parser.add_argument(
        '--fixture-queries',
        type=Path,
        default=oracle.DEFAULT_FIXTURE_DIR / 'queries.jsonl',
        help='Query fixture JSONL used when --dataset-mode=fixture-jsonl.',
    )
    parser.add_argument(
        '--source-name',
        default='',
        help='Dataset name passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--base-file',
        type=Path,
        help='Base/document vector source passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--query-file',
        type=Path,
        help='Query vector source passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--base-format',
        default='auto',
        choices=['auto', 'hdf5', 'fbin', 'u8bin', 'i8bin'],
        help='Input format for --base-file.',
    )
    parser.add_argument(
        '--query-format',
        default='auto',
        choices=['auto', 'hdf5', 'fbin', 'u8bin', 'i8bin'],
        help='Input format for --query-file.',
    )
    parser.add_argument(
        '--hdf5-base-key',
        default='train',
        help='Dataset key inside HDF5 used for document vectors.',
    )
    parser.add_argument(
        '--hdf5-query-key',
        default='test',
        help='Dataset key inside HDF5 used for query vectors.',
    )
    parser.add_argument(
        '--vector-source',
        default='sql-array',
        choices=['sql-array', 'pgvector-exact', 'vectorchord-rq'],
        help='Vector source passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--beir-dataset',
        default=oracle.DEFAULT_BEIR_DATASET,
        help='BEIR dataset name used when --dataset-mode=beir.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=oracle.DEFAULT_QUERY_LIMIT,
        help='Maximum BEIR queries or SQL-slice sampled queries to load.',
    )
    parser.add_argument(
        '--sql-dsn',
        default=oracle.DEFAULT_SQL_DSN,
        help='Source PostgreSQL DSN for sql-slice mode.',
    )
    parser.add_argument(
        '--sql-query',
        default='',
        help='Source SQL passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--vector-metric',
        default=oracle.AUTO_VECTOR_METRIC,
        choices=[oracle.AUTO_VECTOR_METRIC, *sorted(oracle.VALID_VECTOR_METRICS)],
        help='Vector metric passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help='Directory for per-side raw benchmark JSON and stdout files.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='Summary JSON output path.',
    )
    parser.add_argument(
        '--output-detail',
        default=oracle.DEFAULT_OUTPUT_DETAIL,
        choices=oracle.VALID_OUTPUT_DETAILS,
        help='Detail level passed to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--skip-oracle-candidates',
        action='store_true',
        help='Forward --skip-oracle-candidates to benchmark_bm25v_postgres.py.',
    )
    parser.add_argument(
        '--load-method',
        default='copy',
        choices=['copy', 'executemany'],
        help='Forward --load-method to benchmark_bm25v_postgres.py.',
    )
    return parser.parse_args()


def run(
    args: list[str],
    cwd: Path = REPO_ROOT,
    stdout_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    if stdout_path is None:
        return subprocess.run(
            args,
            cwd=cwd,
            check=True,
            text=True,
            capture_output=True,
        )
    with stdout_path.open('w', encoding='utf-8') as stdout:
        return subprocess.run(
            args,
            cwd=cwd,
            check=True,
            text=True,
            stdout=stdout,
            stderr=subprocess.PIPE,
        )


def git(args: list[str], cwd: Path = REPO_ROOT) -> str:
    result = run(['git', *args], cwd=cwd)
    return result.stdout.strip()


def resolve_ref(ref: str) -> str:
    return git(['rev-parse', ref])


def short_sha(sha: str) -> str:
    return sha[:12]


def add_worktree(root: Path, label: str, sha: str) -> Path:
    worktree = root / label
    run(['git', 'worktree', 'add', '--detach', str(worktree), sha])
    return worktree


def remove_worktree(path: Path) -> None:
    if path.exists():
        subprocess.run(
            ['git', 'worktree', 'remove', '--force', str(path)],
            cwd=REPO_ROOT,
            check=False,
            text=True,
            capture_output=True,
        )


def install_ref(worktree: Path, command: str) -> None:
    subprocess.run(
        command,
        cwd=worktree,
        shell=True,
        check=True,
        text=True,
    )


def benchmark_database_name(prefix: str, label: str, sha: str) -> str:
    return f'{prefix}_{label}_{short_sha(sha)}'


def run_postgres_side(
    label: str,
    sha: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    output_path = args.output_dir / f'{label}-{short_sha(sha)}.json'
    stdout_path = args.output_dir / f'{label}-{short_sha(sha)}.stdout'
    database = benchmark_database_name(args.database_prefix, label, sha)
    command = [
        sys.executable,
        str(POSTGRES_RUNNER),
        '--admin-dsn',
        args.admin_dsn,
        '--database',
        database,
        '--docs',
        str(args.docs),
        '--candidate-ks',
        args.candidate_ks,
        '--repeats',
        str(args.repeats),
        '--dataset-mode',
        args.dataset_mode,
        '--vector-source',
        args.vector_source,
        '--beir-dataset',
        args.beir_dataset,
        '--query-limit',
        str(args.query_limit),
        '--sql-dsn',
        args.sql_dsn,
        '--sql-query',
        args.sql_query,
        '--vector-metric',
        args.vector_metric,
        '--fixture-docs',
        str(args.fixture_docs),
        '--fixture-queries',
        str(args.fixture_queries),
        '--source-name',
        args.source_name,
        '--base-format',
        args.base_format,
        '--query-format',
        args.query_format,
        '--hdf5-base-key',
        args.hdf5_base_key,
        '--hdf5-query-key',
        args.hdf5_query_key,
        '--output-detail',
        args.output_detail,
        '--load-method',
        args.load_method,
        '--output',
        str(output_path),
    ]
    if args.skip_oracle_candidates:
        command.append('--skip-oracle-candidates')
    if args.base_file is not None:
        command.extend(['--base-file', str(args.base_file)])
    if args.query_file is not None:
        command.extend(['--query-file', str(args.query_file)])
    started = time.perf_counter()
    run(command, cwd=REPO_ROOT, stdout_path=stdout_path)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    payload = json.loads(output_path.read_text('utf-8'))
    return {
        'label': label,
        'sha': sha,
        'database': database,
        'output': str(output_path),
        'stdout': str(stdout_path),
        'elapsed_ms': elapsed_ms,
        'payload': payload,
    }


def metric_at(
    payload: dict[str, Any],
    candidate_k: str,
    variant: str,
) -> dict[str, Any]:
    return payload['postgres']['candidate_windows'][candidate_k][variant]


def compare_payloads(
    main_payload: dict[str, Any],
    branch_payload: dict[str, Any],
) -> dict[str, Any]:
    main_windows = main_payload['postgres']['candidate_windows']
    branch_windows = branch_payload['postgres']['candidate_windows']
    comparison: dict[str, Any] = {}
    for candidate_k in sorted(
        set(main_windows.keys()) | set(branch_windows.keys()),
        key=int,
    ):
        comparison[candidate_k] = {}
        main_variants = main_windows.get(candidate_k, {})
        branch_variants = branch_windows.get(candidate_k, {})
        for variant in sorted(
            set(main_variants.keys()) | set(branch_variants.keys())
        ):
            if variant not in main_variants or variant not in branch_variants:
                comparison[candidate_k][variant] = {
                    'present_in_main': variant in main_variants,
                    'present_in_branch': variant in branch_variants,
                }
                continue
            main_metric = metric_at(main_payload, candidate_k, variant)
            branch_metric = metric_at(branch_payload, candidate_k, variant)
            main_query = main_metric['query']
            branch_query = branch_metric['query']
            main_quality = main_metric['quality']
            branch_quality = branch_metric['quality']
            main_ms = float(main_query['mean_ms'])
            branch_ms = float(branch_query['mean_ms'])
            comparison[candidate_k][variant] = {
                'main_mean_ms': main_ms,
                'branch_mean_ms': branch_ms,
                'latency_ratio': branch_ms / main_ms if main_ms else None,
                'main_p95_ms': main_query['p95_ms'],
                'branch_p95_ms': branch_query['p95_ms'],
                'main_recall_at_k': main_quality['recall_at_k'],
                'branch_recall_at_k': branch_quality['recall_at_k'],
                'recall_delta': (
                    branch_quality['recall_at_k'] -
                    main_quality['recall_at_k']
                ),
                'main_ndcg_at_k': main_quality['ndcg_at_k'],
                'branch_ndcg_at_k': branch_quality['ndcg_at_k'],
                'ndcg_delta': (
                    branch_quality['ndcg_at_k'] -
                    main_quality['ndcg_at_k']
                ),
            }
    return comparison


def run_with_optional_worktrees(args: argparse.Namespace) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, str | None],
]:
    main_sha = resolve_ref(args.main_ref)
    branch_sha = resolve_ref(args.branch_ref)
    worktrees: dict[str, Path] = {}
    install_paths: dict[str, str | None] = {
        'main': None,
        'branch': None,
    }
    if args.install_command:
        temp_root = Path(
            tempfile.mkdtemp(prefix='psql_bm25s_bm25v_compare_')
        )
        try:
            worktrees['main'] = add_worktree(temp_root, 'main', main_sha)
            worktrees['branch'] = add_worktree(
                temp_root,
                'branch',
                branch_sha,
            )
            for label, worktree in worktrees.items():
                install_ref(worktree, args.install_command)
                install_paths[label] = str(worktree)
            main_result = run_postgres_side('main', main_sha, args)
            branch_result = run_postgres_side('branch', branch_sha, args)
        finally:
            for worktree in worktrees.values():
                remove_worktree(worktree)
            shutil.rmtree(temp_root, ignore_errors=True)
    else:
        main_result = run_postgres_side('main', main_sha, args)
        branch_result = run_postgres_side('branch', branch_sha, args)
    return main_result, branch_result, install_paths


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    main_result, branch_result, install_paths = run_with_optional_worktrees(
        args,
    )
    main_payload = main_result['payload']
    branch_payload = branch_result['payload']
    payload = {
        'run_id': str(uuid.uuid4()),
        'git_commit': oracle.run_git(['rev-parse', 'HEAD']),
        'branch': oracle.run_git(['branch', '--show-current']),
        'started_at': oracle.datetime.now(oracle.timezone.utc).isoformat(),
        'host': platform.node(),
        'platform': platform.platform(),
        'python': platform.python_version(),
        'refs': {
            'main_ref': args.main_ref,
            'main_sha': main_result['sha'],
            'branch_ref': args.branch_ref,
            'branch_sha': branch_result['sha'],
        },
        'install': {
            'command': args.install_command,
            'worktrees': install_paths,
            'note': (
                'No install command was provided; both sides used the '
                'currently installed PostgreSQL extension.'
                if args.install_command is None
                else 'Each ref was installed before its benchmark run.'
            ),
        },
        'benchmark': {
            'docs': args.docs,
            'candidate_ks': oracle.parse_candidate_ks(args.candidate_ks),
            'repeats': args.repeats,
            'dataset_mode': args.dataset_mode,
            'vector_source': args.vector_source,
            'beir_dataset': args.beir_dataset,
            'query_limit': args.query_limit,
            'sql_dsn': args.sql_dsn,
            'sql_query': args.sql_query,
            'vector_metric': args.vector_metric,
            'fixture_docs': str(args.fixture_docs),
            'fixture_queries': str(args.fixture_queries),
            'source_name': args.source_name,
            'base_file': str(args.base_file) if args.base_file else None,
            'query_file': str(args.query_file) if args.query_file else None,
            'base_format': args.base_format,
            'query_format': args.query_format,
            'hdf5_base_key': args.hdf5_base_key,
            'hdf5_query_key': args.hdf5_query_key,
            'output_detail': args.output_detail,
            'skip_oracle_candidates': args.skip_oracle_candidates,
            'load_method': args.load_method,
        },
        'outputs': {
            'main': {
                key: value
                for key, value in main_result.items()
                if key != 'payload'
            },
            'branch': {
                key: value
                for key, value in branch_result.items()
                if key != 'payload'
            },
        },
        'dataset': branch_payload['dataset'],
        'comparison': compare_payloads(main_payload, branch_payload),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + '\n', 'utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
