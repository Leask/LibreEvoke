#!/usr/bin/env python3

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PG_BIN = Path('/opt/homebrew/opt/postgresql@18/bin')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Run the PostgreSQL extension regression in an isolated, '
            'preloaded temporary cluster.'
        ),
    )
    parser.add_argument('--pg-bin', type=Path, default=DEFAULT_PG_BIN)
    parser.add_argument(
        '--output-dir',
        type=Path,
        help='Keep pg_regress output in this directory.',
    )
    return parser.parse_args()


def find_pg_regress(pg_bin: Path) -> Path:
    pg_config = pg_bin / 'pg_config'
    result = subprocess.run(
        [str(pg_config), '--pgxs'],
        text=True,
        capture_output=True,
        check=True,
    )
    pgxs = Path(result.stdout.strip()).resolve()
    pg_regress = pgxs.parents[1] / 'test/regress/pg_regress'
    if not pg_regress.is_file():
        raise FileNotFoundError(
            f'pg_regress was not found relative to {pgxs}: {pg_regress}'
        )
    return pg_regress


def reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(('127.0.0.1', 0))
        return int(listener.getsockname()[1])


def print_failure_artifacts(output_dir: Path) -> None:
    for name in ('regression.diffs', 'regression.out'):
        path = output_dir / name
        if not path.is_file():
            continue
        print(f'--- {name} ---', file=sys.stderr)
        print(path.read_text(encoding='utf-8'), file=sys.stderr)


def run_regression(
    pg_bin: Path,
    work_root: Path,
    output_dir: Path,
    *,
    regression_name: str,
    shared_cache_mb: int,
) -> int:
    pg_regress = find_pg_regress(pg_bin)
    instance_dir = work_root / 'instance'
    config_path = work_root / 'postgresql.conf'
    config_lines = [
        "shared_preload_libraries = 'ii42'",
        'max_worker_processes = 16',
    ]
    if shared_cache_mb > 0:
        config_lines.append(
            'ii42.shared_generation_cache_size = '
            f"'{shared_cache_mb}MB'"
        )
    config_path.write_text(
        '\n'.join(config_lines) + '\n',
        encoding='utf-8',
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(pg_regress),
        f'--inputdir={REPO_ROOT}',
        f'--expecteddir={REPO_ROOT}',
        f'--outputdir={output_dir}',
        f'--bindir={pg_bin}',
        f'--temp-instance={instance_dir}',
        f'--temp-config={config_path}',
        f'--port={reserve_port()}',
        '--dbname=contrib_regression',
        regression_name,
    ]
    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.stdout:
        print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='', file=sys.stderr)
    if result.returncode != 0:
        print_failure_artifacts(output_dir)
    return result.returncode


def main() -> int:
    args = parse_args()
    for executable in ('pg_config', 'initdb', 'postgres', 'psql'):
        path = args.pg_bin / executable
        if not path.is_file():
            raise FileNotFoundError(f'missing PostgreSQL executable: {path}')

    with tempfile.TemporaryDirectory(
        prefix='ii42-extension-regression-'
    ) as temp_dir:
        work_root = Path(temp_dir)
        cases = (
            ('core', 'ii42_integration', 0),
            ('shared-resident', 'ii42_resident_integration', 64),
        )
        for case_name, regression_name, shared_cache_mb in cases:
            case_root = work_root / case_name
            case_root.mkdir(parents=True, exist_ok=True)
            output_root = args.output_dir or work_root / 'output'
            output_dir = output_root / case_name
            result = run_regression(
                args.pg_bin,
                case_root,
                output_dir,
                regression_name=regression_name,
                shared_cache_mb=shared_cache_mb,
            )
            if result != 0:
                return result
        print('Isolated extension regressions passed')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
