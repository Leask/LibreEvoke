#!/usr/bin/env python3
"""Export PostgreSQL BM25v fixtures and run the phase-4 matrix."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_OUTPUT_ROOT = Path(
    '/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/'
    'bm25v_snowflake_pg_phase4',
)
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/'
    'bm25v-phase4-pg-full-current.json',
)
DEFAULT_DATASETS = 'scifact,fiqa,scidocs,quora'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run BM25v phase-4 matrix from PostgreSQL full store.',
    )
    parser.add_argument('--dsn', default='dbname=bm25v_snowflake_full')
    parser.add_argument('--schema', default='bm25v')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--datasets', default=DEFAULT_DATASETS)
    parser.add_argument('--docs-limit', type=int, default=5000)
    parser.add_argument('--query-limit', type=int, default=100)
    parser.add_argument('--tail-ratios', default='0,0.10,0.20')
    parser.add_argument('--visit-budget', type=int, default=500)
    parser.add_argument('--entry-limit', type=int, default=384)
    parser.add_argument('--source-probe-limit', type=int, default=256)
    parser.add_argument('--allow-loading', action='store_true')
    parser.add_argument('--skip-export', action='store_true')
    return parser.parse_args()


def run(command: list[str]) -> None:
    print('+ ' + ' '.join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    if not args.skip_export:
        export_command = [
            sys.executable,
            'scripts/export_bm25v_pg_fixture.py',
            '--dsn',
            args.dsn,
            '--schema',
            args.schema,
            '--output-root',
            str(args.output_root),
            '--datasets',
            args.datasets,
            '--docs-limit',
            str(args.docs_limit),
            '--query-limit',
            str(args.query_limit),
            '--overwrite',
        ]
        if args.allow_loading:
            export_command.append('--allow-loading')
        run(export_command)

    matrix_command = [
        sys.executable,
        'scripts/benchmark_bm25v_phase4_recall_matrix.py',
        '--fixture-root',
        str(args.output_root),
        '--datasets',
        args.datasets,
        '--model',
        'snowflake-256',
        '--docs-limit',
        str(args.docs_limit),
        '--query-limit',
        str(args.query_limit),
        '--tail-ratios',
        args.tail_ratios,
        '--visit-budget',
        str(args.visit_budget),
        '--entry-limit',
        str(args.entry_limit),
        '--source-probe-limit',
        str(args.source_probe_limit),
        '--output',
        str(args.output),
    ]
    run(matrix_command)


if __name__ == '__main__':
    main()
