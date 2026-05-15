#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_OUTPUT_ROOT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_dataset_cache') /
    'bm25v_snowflake_2k_15'
)
DEFAULT_DATABASE = 'bm25v_snowflake_2k'
DEFAULT_TEI_URL = 'http://100.86.174.112:38080,http://100.86.174.112:38081'
DATASETS = (
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Prepare and load the 15 qrels-aware Snowflake-256 BM25v '
            'standard BEIR fixtures.'
        )
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help='Fixture output root.',
    )
    parser.add_argument(
        '--database',
        default=DEFAULT_DATABASE,
        help='Local PostgreSQL database used by the loader.',
    )
    parser.add_argument(
        '--tei-url',
        default=os.environ.get(
            'BM25V_TEI_URLS',
            os.environ.get('BM25V_TEI_URL', DEFAULT_TEI_URL),
        ),
        help='Comma-separated TEI endpoint roots or /embed URLs.',
    )
    parser.add_argument(
        '--docs-limit',
        type=int,
        default=2000,
        help='Documents per qrels-aware fixture.',
    )
    parser.add_argument(
        '--query-limit',
        type=int,
        default=100,
        help='Queries per qrels-aware fixture.',
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='TEI embedding batch size.',
    )
    parser.add_argument(
        '--max-text-chars',
        type=int,
        default=1536,
        help='Character cap before embedding.',
    )
    parser.add_argument(
        '--datasets',
        default=','.join(DATASETS),
        help='Comma-separated BEIR dataset names to run.',
    )
    parser.add_argument(
        '--start-at',
        default='',
        help='Skip datasets before this dataset name.',
    )
    parser.add_argument(
        '--no-load',
        action='store_true',
        help='Prepare fixture files only; do not load PostgreSQL.',
    )
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Skip fixture generation when metadata already exists.',
    )
    return parser.parse_args()


def run_step(command: list[str], env: dict[str, str]) -> None:
    print('+ ' + ' '.join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def selected_datasets(datasets_arg: str, start_at: str) -> list[str]:
    datasets = [item.strip() for item in datasets_arg.split(',') if item.strip()]
    unknown = sorted(set(datasets) - set(DATASETS))
    if unknown:
        raise ValueError(f'Unknown dataset names: {unknown}')
    if not start_at:
        return datasets
    if start_at not in datasets:
        raise ValueError(f'--start-at dataset not selected: {start_at}')
    return datasets[datasets.index(start_at):]


def main() -> None:
    args = parse_args()
    repo = Path(__file__).resolve().parent.parent
    args.output_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['BM25V_TEI_URL'] = args.tei_url
    reset_schema = not bool(args.start_at)

    for dataset in selected_datasets(args.datasets, args.start_at):
        profile = f'beir-{dataset}-snowflake-256'
        metadata_path = args.output_root / profile / 'metadata.json'
        started = time.perf_counter()
        print(f'=== prepare {profile} ===', flush=True)
        if args.skip_existing and metadata_path.exists():
            print(f'skip existing fixture: {metadata_path}', flush=True)
        else:
            run_step(
                [
                    sys.executable,
                    'scripts/prepare_bm25v_standard_datasets.py',
                    '--profile',
                    profile,
                    '--output-root',
                    str(args.output_root),
                    '--docs-limit',
                    str(args.docs_limit),
                    '--query-limit',
                    str(args.query_limit),
                    '--qrels-aware',
                    '--embedding-backend',
                    'tei',
                    '--batch-size',
                    str(args.batch_size),
                    '--max-text-chars',
                    str(args.max_text_chars),
                    '--progress-every-batches',
                    '5',
                    '--overwrite',
                ],
                env,
            )
        if not args.no_load:
            print(f'=== load {profile} ===', flush=True)
            command = [
                sys.executable,
                'scripts/load_bm25v_standard_fixtures_to_pg.py',
                '--fixture-root',
                str(args.output_root),
                '--database',
                args.database,
                '--profiles',
                profile,
            ]
            if reset_schema:
                command.append('--reset-schema')
            run_step(command, env)
            reset_schema = False
        elapsed = time.perf_counter() - started
        print(f'=== done {profile}: {elapsed:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
