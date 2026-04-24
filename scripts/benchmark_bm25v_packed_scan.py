#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / 'scripts' / 'bm25v_packed_scan_bench.c'
DEFAULT_OUTPUT = Path(
    'docs/performance/data/diagnostics/bm25v-packed-scan-current.json'
)
DEFAULT_BUILD_DIR = Path('/tmp/psql_bm25s_bm25v_packed_scan')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the native BM25v packed-code scan microbenchmark.'
    )
    parser.add_argument(
        '--docs',
        type=int,
        default=20000,
        help='Synthetic document/vector count.',
    )
    parser.add_argument(
        '--dim',
        type=int,
        default=960,
        help='Vector dimensions per record.',
    )
    parser.add_argument(
        '--levels',
        type=int,
        default=256,
        help='Scalar quantization levels. The C fixture supports 2..256.',
    )
    parser.add_argument(
        '--k',
        type=int,
        default=10,
        help='Top-k gate target.',
    )
    parser.add_argument(
        '--warmup',
        type=int,
        default=3,
        help='Warmup iterations before timing.',
    )
    parser.add_argument(
        '--repeats',
        type=int,
        default=10,
        help='Timed benchmark iterations.',
    )
    parser.add_argument(
        '--cc',
        default='cc',
        help='C compiler command.',
    )
    parser.add_argument(
        '--cflags',
        default='-O3 -std=c11 -Wall -Wextra -pedantic',
        help='Compiler flags used for the benchmark binary.',
    )
    parser.add_argument(
        '--build-dir',
        type=Path,
        default=DEFAULT_BUILD_DIR,
        help='Directory for the compiled benchmark binary.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT,
        help='JSON output path.',
    )
    return parser.parse_args()


def run(
    args: list[str],
    cwd: Path = REPO_ROOT,
    capture_stdout: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=capture_stdout,
    )


def git_text(args: list[str]) -> str:
    try:
        completed = run(['git', *args])
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ''
    return completed.stdout.strip()


def compile_benchmark(args: argparse.Namespace) -> Path:
    build_dir = args.build_dir
    binary = build_dir / 'bm25v_packed_scan_bench'
    cflags = args.cflags.split()

    build_dir.mkdir(parents=True, exist_ok=True)
    compile_args = [
        args.cc,
        *cflags,
        str(SOURCE),
        '-o',
        str(binary),
        '-lm',
    ]
    run(compile_args, capture_stdout=True)
    return binary


def run_benchmark(binary: Path, args: argparse.Namespace) -> dict[str, Any]:
    completed = run(
        [
            str(binary),
            str(args.docs),
            str(args.dim),
            str(args.levels),
            str(args.k),
            str(args.warmup),
            str(args.repeats),
        ],
        capture_stdout=True,
    )
    return json.loads(completed.stdout)


def add_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    payload = dict(payload)
    payload['run_id'] = str(uuid.uuid4())
    payload['created_at_unix'] = time.time()
    payload['git_commit'] = git_text(['rev-parse', 'HEAD'])
    payload['git_branch'] = git_text(['branch', '--show-current'])
    payload['platform'] = {
        'machine': platform.machine(),
        'processor': platform.processor(),
        'system': platform.system(),
        'release': platform.release(),
        'python': platform.python_version(),
    }
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()

    if not SOURCE.exists():
        raise SystemExit(f'missing benchmark source: {SOURCE}')
    if shutil.which(args.cc) is None:
        raise SystemExit(f'missing C compiler: {args.cc}')

    with tempfile.TemporaryDirectory(
        prefix='bm25v-packed-scan-',
        dir=str(args.build_dir.parent),
    ) as temp_dir:
        args.build_dir = Path(temp_dir)
        binary = compile_benchmark(args)
        payload = run_benchmark(binary, args)

    payload = add_metadata(payload)
    write_json(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
