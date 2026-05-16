#!/usr/bin/env python3
"""Watch and restart the BM25v full BEIR embedding loader."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import psycopg

from prepare_bm25v_standard_datasets import BEIR_STANDARD_DATASETS


DEFAULT_ENDPOINTS = (
    'http://100.86.174.112:38080,'
    'http://100.86.174.112:38081,'
    'http://100.79.155.97:38081,'
    'http://100.123.2.95:38081,'
    'http://192.168.1.132:38082,'
    'http://127.0.0.1:38083'
)
DEFAULT_TEI_MAX_BATCH_SIZE = '256,256,256,256,64,64'
DEFAULT_TEI_WORKERS_PER_ENDPOINT = '2,2,2,2,1,1'
DEFAULT_TEI_SCHEDULER_WAVES = 3
DEFAULT_LOG = Path('/tmp/bm25v_full_loader_watch.jsonl')
DEFAULT_LOADER_LOG = Path('/tmp/bm25v_full_loader_run.log')
LOADER_PATTERN = (
    'load_bm25v_full_beir_to_pg.py --database bm25v_snowflake_full'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Watch and restart the BM25v full embedding loader.',
    )
    parser.add_argument('--dsn', default='dbname=bm25v_snowflake_full')
    parser.add_argument('--database', default='bm25v_snowflake_full')
    parser.add_argument('--schema', default='bm25v')
    parser.add_argument('--endpoints', default=DEFAULT_ENDPOINTS)
    parser.add_argument('--interval-seconds', type=int, default=180)
    parser.add_argument('--health-timeout-seconds', type=float, default=8.0)
    parser.add_argument(
        '--batch-size',
        type=int,
        default=0,
        help=(
            'Rows per embedding/insert batch. 0 auto-sizes to '
            'sum(healthy endpoint max batch sizes) * workers * waves.'
        ),
    )
    parser.add_argument(
        '--tei-workers-per-endpoint',
        default=DEFAULT_TEI_WORKERS_PER_ENDPOINT,
    )
    parser.add_argument('--tei-max-batch-size', default=DEFAULT_TEI_MAX_BATCH_SIZE)
    parser.add_argument(
        '--tei-scheduler-waves',
        type=int,
        default=DEFAULT_TEI_SCHEDULER_WAVES,
    )
    parser.add_argument('--progress-every-batches', type=int, default=20)
    parser.add_argument('--log', type=Path, default=DEFAULT_LOG)
    parser.add_argument('--loader-log', type=Path, default=DEFAULT_LOADER_LOG)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--no-restart', action='store_true')
    return parser.parse_args()


def now_text() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def endpoint_root(value: str) -> str:
    value = value.rstrip('/')
    if value.endswith('/embed'):
        return value[:-6]
    return value


def embed_url(root: str) -> str:
    return endpoint_root(root) + '/embed'


def split_endpoints(value: str) -> list[str]:
    return [endpoint_root(item.strip()) for item in value.split(',') if item.strip()]


def split_max_batch_sizes(value: str, endpoint_count: int) -> list[int]:
    parts = [item.strip() for item in value.split(',') if item.strip()]
    if not parts:
        parts = ['64']
    sizes = [int(item) for item in parts]
    if any(size <= 0 for size in sizes):
        raise ValueError('--tei-max-batch-size values must be positive')
    if len(sizes) == 1:
        return sizes * endpoint_count
    if len(sizes) != endpoint_count:
        raise ValueError(
            '--tei-max-batch-size must be one integer or match --endpoints'
        )
    return sizes


def split_worker_counts(value: str, endpoint_count: int) -> list[int]:
    parts = [item.strip() for item in value.split(',') if item.strip()]
    if not parts:
        parts = ['1']
    counts = [int(item) for item in parts]
    if any(count <= 0 for count in counts):
        raise ValueError('--tei-workers-per-endpoint values must be positive')
    if len(counts) == 1:
        return counts * endpoint_count
    if len(counts) != endpoint_count:
        raise ValueError(
            '--tei-workers-per-endpoint must be one integer or match --endpoints'
        )
    return counts


def endpoint_ok(root: str, timeout: float) -> bool:
    payload = json.dumps({'inputs': 'ping'}).encode('utf-8')
    request = urllib.request.Request(
        embed_url(root),
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read())
    except (OSError, urllib.error.URLError, json.JSONDecodeError):
        return False
    return isinstance(data, list) and len(data) == 1


def healthy_endpoint_pairs(
    endpoints: list[str],
    max_batch_sizes: list[int],
    worker_counts: list[int],
    timeout: float,
) -> list[tuple[str, int, int]]:
    return [
        (root, max_batch_size, worker_count)
        for root, max_batch_size, worker_count in zip(
            endpoints,
            max_batch_sizes,
            worker_counts,
        )
        if endpoint_ok(root, timeout)
    ]


def loader_pid() -> int | None:
    result = subprocess.run(
        ['pgrep', '-f', LOADER_PATTERN],
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        line = line.strip()
        if line:
            return int(line)
    return None


def dataset_rows(conn: psycopg.Connection[Any], schema: str) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT beir_dataset, status, documents, queries, qrels,
                   updated_at, completed_at
            FROM {schema}.datasets
            ORDER BY dataset_id
            """
        )
        rows = cur.fetchall()
    return [
        {
            'dataset': str(row[0]),
            'status': str(row[1]),
            'documents': int(row[2]),
            'queries': int(row[3]),
            'qrels': int(row[4]),
            'updated_at': row[5].isoformat(timespec='seconds'),
            'completed_at': (
                None if row[6] is None else row[6].isoformat(timespec='seconds')
            ),
        }
        for row in rows
    ]


def next_dataset(rows: list[dict[str, Any]]) -> str | None:
    loading = [row for row in rows if row['status'] == 'loading']
    if loading:
        return str(loading[0]['dataset'])
    completed = {
        str(row['dataset']) for row in rows if row['status'] == 'completed'
    }
    for dataset in BEIR_STANDARD_DATASETS:
        if dataset not in completed:
            return dataset
    return None


def database_size(conn: psycopg.Connection[Any]) -> str:
    with conn.cursor() as cur:
        cur.execute('SELECT pg_size_pretty(pg_database_size(current_database()))')
        row = cur.fetchone()
    return str(row[0]) if row else 'unknown'


def write_log(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(event, sort_keys=True) + '\n')


def start_loader(
    args: argparse.Namespace,
    dataset: str,
    endpoints: list[str],
    max_batch_sizes: list[int],
    worker_counts: list[int],
) -> int:
    batch_size = loader_batch_size(args, max_batch_sizes, worker_counts)
    command = [
        sys.executable,
        'scripts/load_bm25v_full_beir_to_pg.py',
        '--database',
        args.database,
        '--start-at',
        dataset,
        '--tei-url',
        ','.join(endpoints),
        '--batch-size',
        str(batch_size),
        '--tei-workers-per-endpoint',
        ','.join(str(count) for count in worker_counts),
        '--tei-max-batch-size',
        ','.join(str(size) for size in max_batch_sizes),
        '--tei-scheduler-waves',
        str(args.tei_scheduler_waves),
        '--progress-every-batches',
        str(args.progress_every_batches),
    ]
    args.loader_log.parent.mkdir(parents=True, exist_ok=True)
    with args.loader_log.open('a', encoding='utf-8') as log_handle:
        log_handle.write(
            f'\n=== {now_text()} start loader dataset={dataset} ===\n'
        )
        log_handle.write(' '.join(command) + '\n')
        log_handle.flush()
        process = subprocess.Popen(
            command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    return int(process.pid)


def loader_batch_size(
    args: argparse.Namespace,
    max_batch_sizes: list[int],
    worker_counts: list[int],
) -> int:
    if args.batch_size > 0:
        return args.batch_size
    if args.tei_scheduler_waves <= 0:
        raise ValueError('--tei-scheduler-waves must be positive')
    return (
        sum(
            max_batch_size * worker_count
            for max_batch_size, worker_count in zip(
                max_batch_sizes,
                worker_counts,
            )
        ) *
        args.tei_scheduler_waves
    )


def check_once(args: argparse.Namespace) -> dict[str, Any]:
    endpoints = split_endpoints(args.endpoints)
    max_batch_sizes = split_max_batch_sizes(
        args.tei_max_batch_size,
        len(endpoints),
    )
    worker_counts = split_worker_counts(
        args.tei_workers_per_endpoint,
        len(endpoints),
    )
    healthy_pairs = healthy_endpoint_pairs(
        endpoints,
        max_batch_sizes,
        worker_counts,
        args.health_timeout_seconds,
    )
    healthy = [root for root, _, _ in healthy_pairs]
    healthy_max_batch_sizes = [size for _, size, _ in healthy_pairs]
    healthy_worker_counts = [count for _, _, count in healthy_pairs]
    pid = loader_pid()
    with psycopg.connect(args.dsn) as conn:
        rows = dataset_rows(conn, args.schema)
        current = next_dataset(rows)
        size = database_size(conn)
    event: dict[str, Any] = {
        'time': now_text(),
        'loader_pid': pid,
        'healthy_endpoints': healthy,
        'healthy_max_batch_sizes': healthy_max_batch_sizes,
        'healthy_worker_counts': healthy_worker_counts,
        'healthy_endpoint_count': len(healthy),
        'loader_batch_size': loader_batch_size(
            args,
            healthy_max_batch_sizes,
            healthy_worker_counts,
        ),
        'loader_log': str(args.loader_log),
        'tei_scheduler_waves': args.tei_scheduler_waves,
        'current_dataset': current,
        'database_size': size,
        'datasets': rows,
    }
    if pid is None and current and healthy and not args.no_restart:
        event['started_pid'] = start_loader(
            args,
            current,
            healthy,
            healthy_max_batch_sizes,
            healthy_worker_counts,
        )
    elif pid is None and current and not healthy:
        event['error'] = 'no healthy endpoints; not restarting loader'
    return event


def main() -> None:
    args = parse_args()
    while True:
        event = check_once(args)
        write_log(args.log, event)
        print(json.dumps(event), flush=True)
        if args.once:
            return
        time.sleep(max(15, args.interval_seconds))


if __name__ == '__main__':
    main()
