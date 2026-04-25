#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = REPO_ROOT / 'scripts' / 'benchmark_bm25v_hivf_native_segment.py'
DATASET_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_dataset_cache')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run large-fixture BM25v hIVF native correctness guards.',
    )
    parser.add_argument(
        '--scales',
        default='20k,50k',
        help='Comma-separated fixture scales: 20k,50k.',
    )
    parser.add_argument('--query-limit', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--configs', default='32x3x8')
    return parser.parse_args()


def fixture_paths(scale: str) -> tuple[int, Path, Path]:
    docs = int(scale.removesuffix('k')) * 1000
    root = DATASET_ROOT / f'bm25v_standard_gist{scale}' / 'gist1m'
    return docs, root / 'docs.jsonl', root / 'queries.jsonl'


def run_guard(
    scale: str,
    args: argparse.Namespace,
    output: Path,
) -> dict[str, Any]:
    docs, fixture_docs, fixture_queries = fixture_paths(scale)
    if not fixture_docs.exists() or not fixture_queries.exists():
        raise FileNotFoundError(f'missing GIST1M {scale} fixture')
    subprocess.run(
        [
            sys.executable,
            str(BENCHMARK),
            '--fixture-docs',
            str(fixture_docs),
            '--fixture-queries',
            str(fixture_queries),
            '--docs',
            str(docs),
            '--query-limit',
            str(args.query_limit),
            '--configs',
            args.configs,
            '--iterations',
            '1',
            '--leaf-contiguous',
            '--warmup',
            str(args.warmup),
            '--repeats',
            str(args.repeats),
            '--output',
            str(output),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return json.loads(output.read_text(encoding='utf-8'))


def assert_payload(scale: str, payload: dict[str, Any]) -> None:
    for config in payload['configs']:
        label = config['config']['label']
        if config['candidate_count_delta_max_abs'] != 0.0:
            raise AssertionError(f'{scale} {label}: candidate delta')
        if config['opened_row_count_delta_max_abs'] != 0.0:
            raise AssertionError(f'{scale} {label}: opened-row delta')
        if config['candidate_doc_id_sum_delta_max_abs'] != 0:
            raise AssertionError(f'{scale} {label}: doc-id sum delta')
        if config['candidate_doc_id_xor_mismatches'] != 0:
            raise AssertionError(f'{scale} {label}: doc-id xor mismatch')


def main() -> None:
    args = parse_args()
    scales = [item.strip() for item in args.scales.split(',') if item.strip()]
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        for scale in scales:
            payload = run_guard(scale, args, temp_path / f'{scale}.json')
            assert_payload(scale, payload)
    print('bm25v hIVF large fixture guards passed')


if __name__ == '__main__':
    main()
