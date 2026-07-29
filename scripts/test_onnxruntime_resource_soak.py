#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psycopg


PG_BIN_DEFAULT = Path('/opt/homebrew/opt/postgresql@18/bin')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Soak the shared model runtime worker pool and reject linear '
            'aggregate or per-worker RSS growth.'
        ),
    )
    parser.add_argument('--pg-bin', type=Path, default=PG_BIN_DEFAULT)
    parser.add_argument('--port', type=int, default=55451)
    parser.add_argument('--iterations', type=int, default=120)
    parser.add_argument('--sample-every', type=int, default=10)
    parser.add_argument(
        '--worker-count',
        type=int,
        default=2,
        choices=range(1, 9),
    )
    parser.add_argument(
        '--intra-op-threads',
        type=int,
        default=0,
        choices=range(0, 65),
    )
    parser.add_argument(
        '--client-counts',
        default='',
        help=(
            'Comma-separated concurrent client counts. The default uses the '
            'configured worker count.'
        ),
    )
    parser.add_argument('--max-growth-kb', type=int, default=16384)
    parser.add_argument('--max-slope-kb', type=float, default=64.0)
    parser.add_argument(
        '--model-path',
        type=Path,
        required=True,
        help='Current model checkout.',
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


def ready_worker_pids(status: dict[str, Any]) -> list[int]:
    pids = []
    for worker in status.get('workers', []):
        pid = int(worker.get('pid', 0))
        if worker.get('ready') is True and pid > 0:
            pids.append(pid)
    return sorted(pids)


def pool_rss_sample(
    worker_pids: list[int],
    iteration: int,
) -> dict[str, Any]:
    worker_rss_kb = {
        str(pid): process_rss_kb(pid)
        for pid in worker_pids
    }
    return {
        'iteration': iteration,
        'rss_kb': sum(worker_rss_kb.values()),
        'worker_rss_kb': worker_rss_kb,
    }


def tail_slope_kb(samples: list[dict[str, Any]]) -> float:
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
    dsn: str,
    worker_pids: list[int],
    model_path: Path,
    client_count: int,
    iterations: int,
    sample_every: int,
) -> dict[str, Any]:
    samples = [pool_rss_sample(worker_pids, 0)]
    atom_rows = 0
    request_latency_ms = []
    round_latency_ms = []
    started_at = time.monotonic()

    def query_once(lane: int, iteration: int) -> tuple[bool, float]:
        request_started_at = time.monotonic()
        with psycopg.connect(dsn, autocommit=True) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    'SELECT ii42_runtime_service_query_atoms(%s, %s)',
                    (
                        str(model_path),
                        (
                            f'shared runtime soak lane {lane} '
                            f'query {iteration}'
                        ),
                    ),
                )
                result = cursor.fetchone()[0]
        return (
            isinstance(result, dict) and bool(result.get('atoms')),
            (time.monotonic() - request_started_at) * 1000.0,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=client_count,
    ) as executor:
        for iteration in range(1, iterations + 1):
            round_started_at = time.monotonic()
            futures = [
                executor.submit(query_once, lane, iteration)
                for lane in range(client_count)
            ]
            results = [future.result(timeout=30) for future in futures]
            if not all(success for success, _ in results):
                raise AssertionError(
                    f'shared runtime returned invalid result: {results}'
                )
            request_latency_ms.extend(
                latency_ms
                for _, latency_ms in results
            )
            round_latency_ms.append(
                (time.monotonic() - round_started_at) * 1000.0
            )
            atom_rows += len(results)
            if iteration % sample_every == 0 or iteration == iterations:
                samples.append(pool_rss_sample(worker_pids, iteration))

    growth_kb = samples[-1]['rss_kb'] - samples[0]['rss_kb']
    elapsed_seconds = time.monotonic() - started_at
    worker_growth_kb = {
        str(pid): (
            samples[-1]['worker_rss_kb'][str(pid)]
            - samples[0]['worker_rss_kb'][str(pid)]
        )
        for pid in worker_pids
    }
    return {
        'clients': client_count,
        'iterations': iterations,
        'successful_rows': atom_rows,
        'elapsed_seconds': round(elapsed_seconds, 6),
        'requests_per_second': round(atom_rows / elapsed_seconds, 4),
        'request_latency_ms': {
            'mean': round(statistics.fmean(request_latency_ms), 4),
            'p50': round(statistics.median(request_latency_ms), 4),
            'p95': round(
                sorted(request_latency_ms)[
                    max(0, int(len(request_latency_ms) * 0.95) - 1)
                ],
                4,
            ),
            'maximum': round(max(request_latency_ms), 4),
        },
        'round_latency_ms': {
            'mean': round(statistics.fmean(round_latency_ms), 4),
            'p50': round(statistics.median(round_latency_ms), 4),
            'p95': round(
                sorted(round_latency_ms)[
                    max(0, int(len(round_latency_ms) * 0.95) - 1)
                ],
                4,
            ),
            'maximum': round(max(round_latency_ms), 4),
        },
        'growth_kb': growth_kb,
        'worker_growth_kb': worker_growth_kb,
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
    client_counts = (
        [args.worker_count]
        if not args.client_counts.strip()
        else [
            int(value)
            for value in args.client_counts.split(',')
            if value.strip()
        ]
    )
    if (
        not client_counts
        or any(value < 1 or value > 256 for value in client_counts)
        or len(set(client_counts)) != len(client_counts)
    ):
        raise ValueError(
            '--client-counts must contain unique integers from 1 through 256'
        )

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
            config.write(
                f'ii42.runtime_worker_count = {args.worker_count}\n'
            )
            config.write(
                'ii42.onnxruntime_intra_op_threads = '
                f'{args.intra_op_threads}\n'
            )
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
                dsn = (
                    f'host={socket_dir} port={args.port} '
                    'dbname=postgres'
                )
                with connection.cursor() as cursor:
                    cursor.execute('CREATE EXTENSION ii42')
                    warm_barrier = threading.Barrier(args.worker_count)

                    def warm_lane(lane: int, warmup_round: int) -> bool:
                        texts = [
                            (
                                f'pool warmup round {warmup_round} '
                                f'lane {lane} row {row} '
                                + ('semantic runtime warmup ' * 8)
                            )
                            for row in range(32)
                        ]
                        with psycopg.connect(
                            dsn,
                            autocommit=True,
                        ) as warm_connection:
                            warm_barrier.wait(timeout=10)
                            with warm_connection.cursor() as warm_cursor:
                                warm_cursor.execute(
                                    'SELECT '
                                    'ii42_runtime_service_query_atoms_batch'
                                    '(%s, %s)',
                                    (str(model_path), texts),
                                )
                                return warm_cursor.fetchone() is not None

                    with concurrent.futures.ThreadPoolExecutor(
                        max_workers=args.worker_count,
                    ) as executor:
                        for warmup_round in range(10):
                            futures = [
                                executor.submit(
                                    warm_lane,
                                    lane,
                                    warmup_round,
                                )
                                for lane in range(args.worker_count)
                            ]
                            warm_results = [
                                future.result(timeout=30)
                                for future in futures
                            ]
                            if warm_results != [True] * args.worker_count:
                                raise AssertionError(
                                    'worker pool warmup failed: '
                                    f'{warm_results}'
                                )
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    before = cursor.fetchone()[0]

                worker_pids = ready_worker_pids(before)
                loaded_workers = [
                    worker
                    for worker in before.get('workers', [])
                    if worker.get('affinity_model_loaded') is True
                ]
                if (
                    worker_pids == []
                    or int(before.get('worker_count_ready', 0))
                    != args.worker_count
                    or len(worker_pids) != args.worker_count
                    or len(loaded_workers) != args.worker_count
                ):
                    raise AssertionError(
                        f'shared runtime worker pool is not ready: {before}'
                    )
                phases = {
                    str(client_count): run_phase(
                        dsn,
                        worker_pids,
                        model_path,
                        client_count,
                        args.iterations,
                        args.sample_every,
                    )
                    for client_count in client_counts
                }
                with connection.cursor() as cursor:
                    cursor.execute('SELECT ii42_runtime_service_status()')
                    after = cursor.fetchone()[0]

            gates = {
                'worker_growth_bounded': (
                    all(
                        phase['growth_kb'] <= args.max_growth_kb
                        for phase in phases.values()
                    )
                    and all(
                        growth <= args.max_growth_kb
                        for phase in phases.values()
                        for growth in phase['worker_growth_kb'].values()
                    )
                    and all(
                        phase['tail_slope_kb_per_iteration']
                        <= args.max_slope_kb
                        for phase in phases.values()
                    )
                ),
                'all_requests_succeeded': (
                    all(
                        phase['successful_rows']
                        == args.iterations * phase['clients']
                        for phase in phases.values()
                    )
                    and int(after.get('failures', 0))
                    == int(before.get('failures', 0))
                ),
                'worker_pool_remained_ready': (
                    int(after.get('worker_count_ready', 0))
                    == args.worker_count
                    and ready_worker_pids(after) == worker_pids
                ),
            }
            report = {
                'worker_count': args.worker_count,
                'intra_op_threads': args.intra_op_threads,
                'client_counts': client_counts,
                'worker_pids': worker_pids,
                'limits': {
                    'max_growth_kb': args.max_growth_kb,
                    'max_slope_kb_per_iteration': args.max_slope_kb,
                },
                'shared_runtime_phases': phases,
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
