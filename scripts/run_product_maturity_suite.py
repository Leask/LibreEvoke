#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PG_BIN = Path('/opt/homebrew/opt/postgresql@18/bin')
DEFAULT_OUTPUT = Path('/Volumes/Betty/Tmp/ii42_product_maturity_suite.json')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the II-42 model-backed product maturity suite.',
    )
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--lifecycle-docs', type=int, default=50_000)
    parser.add_argument('--build-job-docs', type=int, default=1_024)
    parser.add_argument('--build-restart-docs', type=int, default=2_048)
    parser.add_argument('--build-job-chunk-rows', type=int, default=257)
    parser.add_argument('--benchmark-bm25-docs', type=int, default=75_000)
    parser.add_argument('--benchmark-sae-docs', type=int, default=12_000)
    parser.add_argument('--benchmark-repeats', type=int, default=4)
    parser.add_argument('--benchmark-concurrency', type=int, default=96)
    parser.add_argument(
        '--skip-benchmark',
        action='store_true',
        help='Run smokes only, skipping the product path benchmark.',
    )
    parser.add_argument(
        '--include-restart-smoke',
        action='store_true',
        help=(
            'Also run the slower background-worker restart smoke. This can '
            'wait for PostgreSQL bgworker restart interval.'
        ),
    )
    parser.add_argument(
        '--restart-wait-seconds',
        type=float,
        default=75.0,
        help='Maximum wait used by --include-restart-smoke.',
    )
    return parser.parse_args()


def run_step(name: str, cmd: list[str | Path]) -> dict[str, Any]:
    started = time.perf_counter()
    result = subprocess.run(
        [str(item) for item in cmd],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    summary: dict[str, Any] = {
        'name': name,
        'command': [str(item) for item in cmd],
        'returncode': result.returncode,
        'elapsed_ms': round(elapsed_ms, 3),
        'stdout_tail': result.stdout[-4000:],
        'stderr_tail': result.stderr[-4000:],
    }
    if result.returncode != 0:
        print(result.stdout, file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f'product maturity step failed: {name}')
    return summary


def benchmark_output_path(output: Path) -> Path:
    stem = output.stem
    return output.with_name(f'{stem}.benchmark.json')


def main() -> int:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    benchmark_output = benchmark_output_path(args.output)
    steps: list[tuple[str, list[str | Path]]] = [
        (
            'product convergence inventory',
            [sys.executable, 'scripts/test_product_convergence_inventory.py'],
        ),
        (
            'product script py_compile',
            [
                sys.executable,
                '-m',
                'py_compile',
                'scripts/test_model_registry_smoke.py',
                'scripts/test_model_parity_suite.py',
                'scripts/test_onnxruntime_smoke.py',
                'scripts/test_runtime_service_required_smoke.py',
                'scripts/test_runtime_service_temp_pg.py',
                'scripts/test_runtime_service_privilege_smoke.py',
                'scripts/test_runtime_service_restart_smoke.py',
                'scripts/test_model_generation_build_job_smoke.py',
                'scripts/test_model_generation_build_job_restart_smoke.py',
                'scripts/test_model_lifecycle_medium_perf.py',
                'scripts/benchmark_ii42_product_path.py',
                'scripts/run_product_maturity_suite.py',
            ],
        ),
        (
            'runtime service required smoke',
            [
                sys.executable,
                'scripts/test_runtime_service_required_smoke.py',
                '--pg-bin',
                args.pg_bin,
            ],
        ),
        (
            'runtime service privilege smoke',
            [
                sys.executable,
                'scripts/test_runtime_service_privilege_smoke.py',
                '--pg-bin',
                args.pg_bin,
            ],
        ),
        (
            'runtime service temp pg smoke',
            [
                sys.executable,
                'scripts/test_runtime_service_temp_pg.py',
                '--pg-bin',
                args.pg_bin,
            ],
        ),
    ]
    if args.include_restart_smoke:
        steps.append(
            (
                'runtime service restart smoke',
                [
                    sys.executable,
                    'scripts/test_runtime_service_restart_smoke.py',
                    '--pg-bin',
                    args.pg_bin,
                    '--restart-wait-seconds',
                    str(args.restart_wait_seconds),
                ],
            )
        )
    steps.extend([
        (
            'generation build job smoke',
            [
                sys.executable,
                'scripts/test_model_generation_build_job_smoke.py',
                '--pg-bin',
                args.pg_bin,
                '--docs',
                str(args.build_job_docs),
                '--chunk-rows',
                str(args.build_job_chunk_rows),
            ],
        ),
        (
            'generation build restart smoke',
            [
                sys.executable,
                'scripts/test_model_generation_build_job_restart_smoke.py',
                '--pg-bin',
                args.pg_bin,
                '--docs',
                str(args.build_restart_docs),
                '--chunk-rows',
                str(args.build_job_chunk_rows),
            ],
        ),
        (
            'mutable lifecycle medium smoke',
            [
                sys.executable,
                'scripts/test_model_lifecycle_medium_perf.py',
                '--pg-bin',
                args.pg_bin,
                '--docs',
                str(args.lifecycle_docs),
            ],
        ),
    ])
    if not args.skip_benchmark:
        steps.append(
            (
                'product path benchmark',
                [
                    sys.executable,
                    'scripts/benchmark_ii42_product_path.py',
                    '--pg-bin',
                    args.pg_bin,
                    '--bm25-docs',
                    str(args.benchmark_bm25_docs),
                    '--sae-docs',
                    str(args.benchmark_sae_docs),
                    '--repeats',
                    str(args.benchmark_repeats),
                    '--concurrency',
                    str(args.benchmark_concurrency),
                    '--output',
                    benchmark_output,
                ],
            )
        )

    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for name, cmd in steps:
            print(f'running: {name}', flush=True)
            results.append(run_step(name, cmd))
    finally:
        suite = {
            'api_version': 'ii42_model_v1',
            'suite': 'ii42_product_maturity',
            'elapsed_ms': round((time.perf_counter() - started) * 1000.0, 3),
            'pg_bin': str(args.pg_bin),
            'output': str(args.output),
            'benchmark_output': None
                if args.skip_benchmark
                else str(benchmark_output),
            'steps': results,
            'passed': all(step['returncode'] == 0 for step in results)
                and len(results) == len(steps),
        }
        args.output.write_text(
            json.dumps(suite, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )

    if len(results) != len(steps):
        return 1
    print(f'product maturity suite passed -> {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
