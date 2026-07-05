#!/usr/bin/env python3
"""Safely sync one completed M603 P1 atom dataset and gate it."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_CHECK_SCRIPT = Path('scripts/check_m603_p1_atom_surface.py')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sync one P1 atom dataset and validate readiness.',
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--dest-root', required=True)
    parser.add_argument('--row-counts-json', type=Path)
    parser.add_argument('--check-script', type=Path, default=DEFAULT_CHECK_SCRIPT)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--skip-gate', action='store_true')
    parser.add_argument('--output-json', type=Path)
    return parser.parse_args()


def join_rsync_root(root: str, dataset: str) -> str:
    if ':' in root and not root.startswith('/'):
        host, path = root.split(':', 1)
        return f'{host}:{path.rstrip("/")}/{dataset}/'
    return str(Path(root) / dataset) + '/'


def is_local_root(root: str) -> bool:
    return ':' not in root or root.startswith('/')


def build_rsync_command(args: argparse.Namespace) -> list[str]:
    command = [
        'rsync',
        '-az',
        '--partial',
        '--append-verify',
    ]
    if not args.execute:
        command.append('--dry-run')
    command.extend([
        join_rsync_root(args.source_root, args.dataset),
        join_rsync_root(args.dest_root, args.dataset),
    ])
    return command


def build_gate_command(args: argparse.Namespace) -> list[str] | None:
    if args.skip_gate or not is_local_root(args.dest_root):
        return None
    command = [
        sys.executable,
        str(args.check_script),
        '--atom-root',
        args.dest_root,
        '--datasets',
        args.dataset,
        '--fail-if-not-ready',
    ]
    if args.row_counts_json is not None:
        command.extend(['--row-counts-json', str(args.row_counts_json)])
    return command


def run_command(command: list[str], *, execute: bool) -> dict[str, Any]:
    result = subprocess.run(
        command,
        capture_output=True,
        check=False,
        text=True,
    )
    return {
        'command': command,
        'execute': execute,
        'returncode': result.returncode,
        'stderr': result.stderr,
        'stdout': result.stdout,
    }


def run_sync(args: argparse.Namespace) -> dict[str, Any]:
    rsync_command = build_rsync_command(args)
    rsync_result = run_command(rsync_command, execute=args.execute)
    gate_command = build_gate_command(args)
    gate_result = None
    if args.execute and rsync_result['returncode'] == 0 and gate_command:
        gate_result = run_command(gate_command, execute=True)
    return {
        'dataset': args.dataset,
        'dest_root': args.dest_root,
        'executed': bool(args.execute),
        'gate': gate_result,
        'ready': (
            bool(args.execute)
            and rsync_result['returncode'] == 0
            and (
                gate_result is None
                or gate_result['returncode'] == 0
            )
        ),
        'rsync': rsync_result,
        'source_root': args.source_root,
    }


def main() -> int:
    args = parse_args()
    payload = run_sync(args)
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding='utf-8')
    print(text, end='')
    if args.execute and not payload['ready']:
        return 1
    if not args.execute and payload['rsync']['returncode'] != 0:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
