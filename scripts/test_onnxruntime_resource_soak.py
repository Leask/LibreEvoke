#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import psycopg


PG_BIN_DEFAULT = Path('/opt/homebrew/opt/postgresql@18/bin')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Soak the current P2 v2 shared runtime worker and reject linear '
            'worker RSS growth.'
        ),
    )
    parser.add_argument('--pg-bin', type=Path, default=PG_BIN_DEFAULT)
    parser.add_argument('--port', type=int, default=55451)
    parser.add_argument('--iterations', type=int, default=120)
    parser.add_argument('--sample-every', type=int, default=10)
    parser.add_argument('--max-growth-kb', type=int, default=16384)
    parser.add_argument('--max-slope-kb', type=float, default=64.0)
    parser.add_argument(
        '--model-path',
        type=Path,
        required=True,
        help='Current P2 runtime ABI v2 model checkout.',
    )
    parser.add_argument('--output', type=Path)
    return parser.parse_args()


def run(
    command: list[str],
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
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


def process_rss_kb(pid: int) -> int:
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


def validate_model(model_path: Path) -> None:
    manifest_path = model_path / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'model manifest is missing: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (
        manifest.get('schema_version') != 1
        or manifest.get('api_version') != 'ii42_model_v1'
        or manifest.get('runtime_abi') != 'ii42_p2_unified_text_atoms_v2'
    ):
        raise ValueError(
            '--model-path must use the current II-42 model contract'
        )


def run_phase(
    connection: psycopg.Connection[Any],
    worker_pid: int,
    model_path: Path,
    iterations: int,
    sample_every: int,
) -> dict[str, Any]:
    samples = [{'iteration': 0, 'rss_kb': process_rss_kb(worker_pid)}]
    atom_rows = 0
    for iteration in range(1, iterations + 1):
        with connection.cursor() as cursor:
            cursor.execute(
                'SELECT ii42_runtime_service_query_atoms(%s, %s)',
                (
                    str(model_path),
                    f'shared runtime soak query {iteration}',
                ),
            )
            result = cursor.fetchone()[0]
        if not isinstance(result, dict) or not result.get('atoms'):
            raise AssertionError(
                f'shared runtime returned invalid result: {result}'
            )
        atom_rows += 1
        if iteration % sample_every == 0 or iteration == iterations:
            samples.append({
                'iteration': iteration,
                'rss_kb': process_rss_kb(worker_pid),
            })

    growth_kb = samples[-1]['rss_kb'] - samples[0]['rss_kb']
    return {
        'iterations': iterations,
        'successful_rows': atom_rows,
        'growth_kb': growth_kb,
        'tail_slope_kb_per_iteration': round(
            tail_slope_kb(samples),
            4,
        ),
        'samples': samples,
    }


def main() -> None:
    args = parse_args()
    if args.iterations < 20 or args.sample_every < 1:
        raise ValueError(
            'iterations must be >= 20 and sample_every must be positive'
        )
    model_path = args.model_path.expanduser().resolve()
    validate_model(model_path)

    with tempfile.TemporaryDirectory(prefix='ii42_ort_soak_') as tmp:
        root = Path(tmp)
        data_dir = root / 'data'
        socket_dir = root / 'socket'
        log_path = root / 'postgres.log'
        socket_dir.mkdir()
        initdb = args.pg_bin / 'initdb'
        pg_ctl = args.pg_bin / 'pg_ctl'
        run([str(initdb), '-D', str(data_dir), '-A', 'trust'])
        with (data_dir / 'postgresql.conf').open(
            'a',
            encoding='utf-8',
        ) as config:
            config.write("\nshared_preload_libraries = 'ii42'\n")
            config.write("ii42.shared_generation_cache_size = '64MB'\n")
            config.write("listen_addresses = ''\n")
            config.write('max_worker_processes = 16\n')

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
            ) as connection:
                with connection.cursor() as cursor:
                    cursor.execute('CREATE EXTENSION ii42')
                    for warmup in range(20):
                        cursor.execute(
                            'SELECT ii42_runtime_service_query_atoms(%s, %s)',
                            (str(model_path), f'warmup {warmup}'),
                        )
                        cursor.fetchone()
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    before = cursor.fetchone()[0]

                worker_pid = int(before.get('worker_pid', 0))
                if worker_pid <= 0 or before.get('worker_ready') is not True:
                    raise AssertionError(
                        f'shared runtime worker is not ready: {before}'
                    )
                phase = run_phase(
                    connection,
                    worker_pid,
                    model_path,
                    args.iterations,
                    args.sample_every,
                )
                with connection.cursor() as cursor:
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    after = cursor.fetchone()[0]

            gates = {
                'worker_growth_bounded': (
                    phase['growth_kb'] <= args.max_growth_kb
                    and phase['tail_slope_kb_per_iteration']
                    <= args.max_slope_kb
                ),
                'all_requests_succeeded': (
                    phase['successful_rows'] == args.iterations
                    and int(after.get('failures', 0))
                    == int(before.get('failures', 0))
                ),
                'worker_remained_ready': (
                    after.get('worker_ready') is True
                    and int(after.get('worker_pid', 0)) == worker_pid
                ),
            }
            report = {
                'worker_pid': worker_pid,
                'limits': {
                    'max_growth_kb': args.max_growth_kb,
                    'max_slope_kb_per_iteration': args.max_slope_kb,
                },
                'shared_runtime_phase': phase,
                'runtime_before': before,
                'runtime_after': after,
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
