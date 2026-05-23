#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
MATRIX_SCRIPT = REPO_ROOT / 'scripts' / 'benchmark_pg18_matrix.py'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-main-vs-branch-bm25-regression-nfcorpus-10run-current.json'
)
DEFAULT_OUTPUT_DIR = Path('/tmp/psql_bm25s_bm25v_bm25_main_regression')
DEFAULT_ADMIN_DSN = 'dbname=postgres user=leask'
DEFAULT_DATASET = 'nfcorpus'
DEFAULT_PATHS = ['psql_bm25s_ids', 'psql_bm25s_text']
METRIC_FIELDS = [
    'build_bytes',
    'build_ms',
    'query_avg_ms',
    'query_count',
    'query_p50_ms',
    'query_p95_ms',
    'query_qps',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run a focused 10-run BM25 main-path regression benchmark for '
            'the BM25v branch against main.'
        ),
    )
    parser.add_argument('--main-ref', default='origin/main')
    parser.add_argument('--branch-ref', default='HEAD')
    parser.add_argument('--dataset', default=DEFAULT_DATASET)
    parser.add_argument('--top-k', type=int, default=1000)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument(
        '--paths',
        nargs='+',
        default=DEFAULT_PATHS,
        choices=DEFAULT_PATHS,
    )
    parser.add_argument(
        '--install-command',
        required=True,
        help='Shell command used to install each ref before benchmarking.',
    )
    parser.add_argument(
        '--admin-dsn',
        default=DEFAULT_ADMIN_DSN,
        help='PostgreSQL admin DSN passed through PSQL_BM25S_BENCH_DSN.',
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--keep-worktrees', action='store_true')
    return parser.parse_args()


def run(
    command: list[str],
    cwd: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
    stdout_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    if stdout_path is None:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            check=True,
            text=True,
            capture_output=True,
        )
    with stdout_path.open('w', encoding='utf-8') as stdout:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            check=True,
            text=True,
            stdout=stdout,
            stderr=subprocess.PIPE,
        )


def run_shell(command: str, cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, shell=True, check=True, text=True)


def git(args: list[str], cwd: Path = REPO_ROOT) -> str:
    return run(['git', *args], cwd=cwd).stdout.strip()


def short_sha(sha: str) -> str:
    return sha[:12]


def add_worktree(root: Path, label: str, sha: str) -> Path:
    worktree = root / label
    run(['git', 'worktree', 'add', '--detach', str(worktree), sha])
    return worktree


def remove_worktree(path: Path) -> None:
    if not path.exists():
        return
    subprocess.run(
        ['git', 'worktree', 'remove', '--force', str(path)],
        cwd=REPO_ROOT,
        check=False,
        text=True,
        capture_output=True,
    )


def matrix_output_metrics(payload: dict[str, Any], dataset: str) -> dict[str, Any]:
    result = payload['results'][dataset]
    if 'error' in result:
        raise RuntimeError(result['error'])
    metrics: dict[str, Any] = {}
    for path in DEFAULT_PATHS:
        if path not in result:
            continue
        row = result[path]
        query = row['query']
        metrics[path] = {
            'build_bytes': row['build_bytes'],
            'build_ms': row['build_ms'],
            'query_avg_ms': query['avg_ms'],
            'query_count': query['count'],
            'query_p50_ms': query['p50_ms'],
            'query_p95_ms': query['p95_ms'],
            'query_qps': query['qps'],
        }
    return metrics


def run_matrix_once(
    label: str,
    sha: str,
    run_index: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    side_dir = args.output_dir / label
    side_dir.mkdir(parents=True, exist_ok=True)
    output_path = side_dir / f'run-{run_index:02d}.json'
    stdout_path = side_dir / f'run-{run_index:02d}.stdout'
    db_prefix = (
        f'psql_bm25s_bm25v_reg_{label}_{run_index:02d}_'
        f'{short_sha(sha)}_'
    )
    env = dict(**os.environ)
    env['PSQL_BM25S_BENCH_DSN'] = args.admin_dsn
    started = time.perf_counter()
    run(
        [
            sys.executable,
            str(MATRIX_SCRIPT),
            '--datasets',
            args.dataset,
            '--paths',
            *args.paths,
            '--top-k',
            str(args.top_k),
            '--db-prefix',
            db_prefix,
            '--output',
            str(output_path),
        ],
        env=env,
        stdout_path=stdout_path,
    )
    elapsed_s = time.perf_counter() - started
    payload = json.loads(output_path.read_text('utf-8'))
    return {
        'run': run_index,
        'output': str(output_path),
        'stdout': str(stdout_path),
        'elapsed_s': elapsed_s,
        'metrics': matrix_output_metrics(payload, args.dataset),
    }


def stat(values: list[float]) -> dict[str, float]:
    return {
        'n': float(len(values)),
        'min': min(values),
        'max': max(values),
        'mean': statistics.fmean(values),
        'median': statistics.median(values),
        'stdev': statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def delta_percent(base: float, candidate: float) -> float | None:
    if base == 0:
        return None
    return (candidate - base) * 100.0 / base


def summarize_side(runs: list[dict[str, Any]], paths: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for path in paths:
        summary[path] = {}
        for metric in METRIC_FIELDS:
            values = [
                float(run['metrics'][path][metric])
                for run in runs
                if path in run['metrics']
            ]
            if values:
                summary[path][metric] = stat(values)
    return summary


def compare_sides(
    main_summary: dict[str, Any],
    branch_summary: dict[str, Any],
    paths: list[str],
) -> dict[str, Any]:
    comparison: dict[str, Any] = {}
    for path in paths:
        comparison[path] = {}
        for metric in METRIC_FIELDS:
            if metric not in main_summary[path] or metric not in branch_summary[path]:
                continue
            main_stat = main_summary[path][metric]
            branch_stat = branch_summary[path][metric]
            comparison[path][metric] = {
                'main': main_stat,
                'branch': branch_stat,
                'delta_mean_percent': delta_percent(
                    main_stat['mean'],
                    branch_stat['mean'],
                ),
                'delta_median_percent': delta_percent(
                    main_stat['median'],
                    branch_stat['median'],
                ),
            }
    return comparison


def run_side(
    label: str,
    sha: str,
    worktree: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    run_shell(args.install_command, worktree)
    runs = []
    for index in range(1, args.repeats + 1):
        runs.append(run_matrix_once(label, sha, index, args))
    return runs


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    main_sha = git(['rev-parse', args.main_ref])
    branch_sha = git(['rev-parse', args.branch_ref])
    temp_root = Path(tempfile.mkdtemp(prefix='psql_bm25s_bm25_reg_refs_'))
    worktrees: dict[str, Path] = {}
    try:
        worktrees['main'] = add_worktree(temp_root, 'main', main_sha)
        worktrees['branch'] = add_worktree(temp_root, 'branch', branch_sha)
        main_runs = run_side('main', main_sha, worktrees['main'], args)
        branch_runs = run_side('branch', branch_sha, worktrees['branch'], args)
    finally:
        if not args.keep_worktrees:
            for path in worktrees.values():
                remove_worktree(path)
            shutil.rmtree(temp_root, ignore_errors=True)

    main_summary = summarize_side(main_runs, args.paths)
    branch_summary = summarize_side(branch_runs, args.paths)
    payload = {
        'run_id': str(uuid.uuid4()),
        'created_at': datetime.now(UTC).isoformat(),
        'scope': 'same-machine BM25 main-path regression',
        'dataset': args.dataset,
        'top_k': args.top_k,
        'repeats': args.repeats,
        'paths': args.paths,
        'main_ref': args.main_ref,
        'main_sha': main_sha,
        'branch_ref': args.branch_ref,
        'branch_sha': branch_sha,
        'install_command': args.install_command,
        'output_dir': str(args.output_dir),
        'runs': {
            'main': main_runs,
            'branch': branch_runs,
        },
        'summary': compare_sides(main_summary, branch_summary, args.paths),
    }
    args.output.write_text(json.dumps(payload, indent=2) + '\n', 'utf-8')
    print(json.dumps(payload['summary'], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
