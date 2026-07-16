#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import psycopg

from test_onnxruntime_smoke import (
    create_corrupt_fixture,
    create_tiny_fixture,
)


PG_BIN_DEFAULT = Path('/opt/homebrew/opt/postgresql@18/bin')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Soak one PostgreSQL backend across transient and failed ONNX '
            'session lifecycles and reject linear RSS growth.'
        ),
    )
    parser.add_argument('--pg-bin', type=Path, default=PG_BIN_DEFAULT)
    parser.add_argument('--port', type=int, default=55451)
    parser.add_argument('--iterations', type=int, default=120)
    parser.add_argument('--sample-every', type=int, default=10)
    parser.add_argument('--max-growth-kb', type=int, default=16384)
    parser.add_argument('--max-slope-kb', type=float, default=64.0)
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def run(command: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        result.check_returncode()
    return result


def backend_rss_kb(pid: int) -> int:
    result = run(['ps', '-o', 'rss=', '-p', str(pid)])
    return int(result.stdout.strip())


def tail_slope_kb(samples: list[dict[str, int]]) -> float:
    tail = samples[len(samples) // 2 :]
    if len(tail) < 2:
        return 0.0
    xs = [float(sample['iteration']) for sample in tail]
    ys = [float(sample['rss_kb']) for sample in tail]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    if denominator == 0.0:
        return 0.0
    numerator = sum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(xs, ys, strict=True)
    )
    return numerator / denominator


def run_phase(
    conn: psycopg.Connection[Any],
    pid: int,
    model_path: Path,
    iterations: int,
    sample_every: int,
    expect_failure: bool,
) -> dict[str, Any]:
    samples = [{'iteration': 0, 'rss_kb': backend_rss_kb(pid)}]
    failures = 0
    for iteration in range(1, iterations + 1):
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    'SELECT ii42_onnxruntime_query_atoms(%s, %s)',
                    (str(model_path), f'ONNX soak query {iteration}'),
                )
                cursor.fetchone()
            if expect_failure:
                raise AssertionError('corrupt ONNX model unexpectedly executed')
        except psycopg.Error as exc:
            if not expect_failure or 'CreateSession' not in str(exc):
                raise
            failures += 1
        if iteration % sample_every == 0 or iteration == iterations:
            samples.append({
                'iteration': iteration,
                'rss_kb': backend_rss_kb(pid),
            })

    growth_kb = samples[-1]['rss_kb'] - samples[0]['rss_kb']
    return {
        'iterations': iterations,
        'expected_failures': expect_failure,
        'observed_failures': failures,
        'growth_kb': growth_kb,
        'tail_slope_kb_per_iteration': round(tail_slope_kb(samples), 4),
        'samples': samples,
    }


def main() -> None:
    args = parse_args()
    if args.iterations < 20 or args.sample_every < 1:
        raise ValueError('iterations must be >= 20 and sample_every positive')

    with tempfile.TemporaryDirectory(prefix='ii42_ort_soak_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        valid_model = create_tiny_fixture(root, 'ii42_soak_valid')
        corrupt_model = create_corrupt_fixture(root)
        initdb = args.pg_bin / 'initdb'
        pg_ctl = args.pg_bin / 'pg_ctl'
        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])

        started = False
        try:
            run([
                str(pg_ctl),
                '-D',
                str(data_dir),
                '-l',
                str(log_path),
                '-o',
                f'-k {socket_dir} -p {args.port}',
                'start',
                '-w',
            ])
            started = True
            with psycopg.connect(
                host=str(socket_dir),
                port=args.port,
                dbname='postgres',
                autocommit=True,
            ) as conn:
                with conn.cursor() as cursor:
                    cursor.execute('CREATE EXTENSION ii42')
                    cursor.execute('SELECT pg_backend_pid()')
                    pid = int(cursor.fetchone()[0])
                    cursor.execute(
                        "SELECT set_config("
                        "'ii42.onnxruntime_session_cache_size', '0', false)"
                    )
                    for warmup in range(20):
                        cursor.execute(
                            'SELECT ii42_onnxruntime_query_atoms(%s, %s)',
                            (str(valid_model), f'warmup {warmup}'),
                        )
                        cursor.fetchone()

                transient = run_phase(
                    conn,
                    pid,
                    valid_model,
                    args.iterations,
                    args.sample_every,
                    False,
                )
                with conn.cursor() as cursor:
                    cursor.execute(
                        "SELECT set_config("
                        "'ii42.onnxruntime_session_cache_size', '1', false)"
                    )
                    cursor.execute('SELECT ii42_onnxruntime_cache_clear()')
                    cursor.fetchone()
                    cursor.execute(
                        'SELECT ii42_onnxruntime_query_atoms(%s, %s)',
                        (str(valid_model), 'healthy cache anchor'),
                    )
                    cursor.fetchone()
                failed = run_phase(
                    conn,
                    pid,
                    corrupt_model,
                    args.iterations,
                    args.sample_every,
                    True,
                )
                with conn.cursor() as cursor:
                    cursor.execute(
                        'SELECT ii42_onnxruntime_query_atoms(%s, %s)',
                        (str(valid_model), 'healthy cache after failed soak'),
                    )
                    healthy_after = cursor.fetchone()[0]
                    cursor.execute('SELECT ii42_onnxruntime_cache_state()')
                    cache_state = cursor.fetchone()[0]

            gates = {
                'transient_growth_bounded': (
                    transient['growth_kb'] <= args.max_growth_kb
                    and transient['tail_slope_kb_per_iteration']
                    <= args.max_slope_kb
                ),
                'failed_growth_bounded': (
                    failed['growth_kb'] <= args.max_growth_kb
                    and failed['tail_slope_kb_per_iteration']
                    <= args.max_slope_kb
                ),
                'all_failures_observed': (
                    failed['observed_failures'] == args.iterations
                ),
                'healthy_cache_survives_failed_soak': (
                    isinstance(healthy_after, dict)
                    and int(cache_state['cached_sessions']) == 1
                    and cache_state['entries'][0]['model_path']
                    == str(valid_model)
                ),
            }
            report = {
                'backend_pid': pid,
                'limits': {
                    'max_growth_kb': args.max_growth_kb,
                    'max_slope_kb_per_iteration': args.max_slope_kb,
                },
                'transient_session_phase': transient,
                'failed_session_phase': failed,
                'gates': gates,
                'all_gates_passed': all(gates.values()),
            }
        finally:
            if started:
                run([
                    str(pg_ctl),
                    '-D',
                    str(data_dir),
                    'stop',
                    '-m',
                    'fast',
                    '-w',
                ], check=False)

    rendered = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')
    if not report['all_gates_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
