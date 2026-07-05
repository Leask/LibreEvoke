#!/usr/bin/env python3
"""Advance one completed M603 P1 dataset through the native path."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_ALPHAS = '0,0.10,0.125'
DEFAULT_ATOM_ROOT = Path('runs/m603_p1_product_atoms_official_beir8_v1')
DEFAULT_BASELINE_ROOT = Path('runs/m603_p1_native_baselines_v1')
DEFAULT_DENSE_ROOT = Path('runs/m603_p1_native_dense_rankings_v1')
DEFAULT_EVAL_ROOT = Path('runs/m603_p1_native_official_beir8_partial_v1')
DEFAULT_ROW_COUNTS = Path(
    'runs/m603_p1_native_official_beir8_partial_v1/'
    'm603_official_beir15_row_counts_from_db.json',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sync, gate, eval, and compile one completed P1 dataset.',
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--surface', default='official_beir8_partial')
    parser.add_argument('--atom-root', type=Path, default=DEFAULT_ATOM_ROOT)
    parser.add_argument('--row-counts-json', type=Path, default=DEFAULT_ROW_COUNTS)
    parser.add_argument('--sync-source-root', default='')
    parser.add_argument('--dense-ranking-root', type=Path, default=DEFAULT_DENSE_ROOT)
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--baseline-root', type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument('--alphas', default=DEFAULT_ALPHAS)
    parser.add_argument(
        '--seen-datasets',
        default='',
        help=(
            'Comma-separated datasets used for training/debugging/selection. '
            'Forwarded to the combined matrix compiler.'
        ),
    )
    parser.add_argument(
        '--clean-heldout-datasets',
        default='',
        help='Comma-separated clean heldout datasets for compiler split labels.',
    )
    parser.add_argument(
        '--default-split',
        choices=('unknown', 'seen_regression', 'clean_heldout'),
        default='seen_regression',
        help=(
            'Compiler split label for unlisted datasets. Defaults to '
            'seen_regression so automated advances cannot accidentally create '
            'clean promotion evidence.'
        ),
    )
    parser.add_argument('--query-mode', default='hybrid')
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--compile-datasets', default='')
    parser.add_argument('--reuse-loaded-atom-table', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--mirror-root', default='')
    parser.add_argument('--output-json', type=Path)
    return parser.parse_args()


def native_matrix_json(args: argparse.Namespace) -> Path:
    return (
        Path(args.eval_root)
        / f'm603_p1_native_{args.surface}_combined_matrix.json'
    )


def native_matrix_md(args: argparse.Namespace) -> Path:
    return (
        Path(args.eval_root)
        / f'm603_p1_native_{args.surface}_combined_matrix.md'
    )


def build_sync_command(args: argparse.Namespace) -> list[str] | None:
    if not args.sync_source_root:
        return None
    command = [
        sys.executable,
        'scripts/sync_m603_p1_atom_dataset.py',
        '--dataset',
        args.dataset,
        '--source-root',
        args.sync_source_root,
        '--dest-root',
        str(args.atom_root),
        '--row-counts-json',
        str(args.row_counts_json),
    ]
    if args.execute:
        command.append('--execute')
    return command


def build_mirror_command(args: argparse.Namespace) -> list[str] | None:
    if not args.mirror_root:
        return None
    command = [
        sys.executable,
        'scripts/sync_m603_p1_atom_dataset.py',
        '--dataset',
        args.dataset,
        '--source-root',
        str(args.atom_root),
        '--dest-root',
        args.mirror_root,
        '--row-counts-json',
        str(args.row_counts_json),
        '--skip-gate',
    ]
    if args.execute:
        command.append('--execute')
    return command


def build_gate_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        'scripts/check_m603_p1_atom_surface.py',
        '--atom-root',
        str(args.atom_root),
        '--datasets',
        args.dataset,
        '--row-counts-json',
        str(args.row_counts_json),
        '--fail-if-not-ready',
    ]


def build_eval_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        'scripts/run_m603_p1_native_surface_matrix.py',
        '--surface',
        args.surface,
        '--datasets',
        args.dataset,
        '--doc-atom-root',
        str(args.atom_root),
        '--dense-ranking-root',
        str(args.dense_ranking_root),
        '--output-root',
        str(args.eval_root),
        '--reuse-existing-output',
        '--alphas',
        args.alphas,
        '--query-mode',
        args.query_mode,
        '--k',
        str(args.k),
        '--skip-build-plan',
    ]
    if args.reuse_loaded_atom_table:
        command.append('--reuse-loaded-atom-table')
    return command

def build_compile_command(args: argparse.Namespace) -> list[str] | None:
    if not args.compile_datasets:
        return None
    return [
        sys.executable,
        'scripts/compile_m603_native_surface_matrix.py',
        '--surface',
        args.surface,
        '--datasets',
        args.compile_datasets,
        '--baseline-root',
        str(args.baseline_root),
        '--eval-root',
        str(args.eval_root),
        '--default-split',
        args.default_split,
        '--seen-datasets',
        args.seen_datasets,
        '--clean-heldout-datasets',
        args.clean_heldout_datasets,
        '--output-json',
        str(native_matrix_json(args)),
        '--output-md',
        str(native_matrix_md(args)),
    ]


def build_commands(args: argparse.Namespace) -> list[list[str]]:
    commands: list[list[str]] = []
    sync_command = build_sync_command(args)
    if sync_command is not None:
        commands.append(sync_command)
    commands.append(build_gate_command(args))
    mirror_command = build_mirror_command(args)
    if mirror_command is not None:
        commands.append(mirror_command)
    commands.append(build_eval_command(args))
    compile_command = build_compile_command(args)
    if compile_command is not None:
        commands.append(compile_command)
    return commands


def run_command(command: list[str], *, execute: bool) -> dict[str, Any]:
    if not execute:
        return {
            'command': command,
            'returncode': None,
            'skipped': True,
        }
    result = subprocess.run(
        command,
        capture_output=True,
        check=False,
        text=True,
    )
    return {
        'command': command,
        'returncode': result.returncode,
        'stderr': result.stderr,
        'stdout': result.stdout,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    results = []
    for command in build_commands(args):
        result = run_command(command, execute=args.execute)
        results.append(result)
        if args.execute and result.get('returncode') != 0:
            break
    ok = all(
        result.get('skipped') is True or result.get('returncode') == 0
        for result in results
    )
    return {
        'compile_datasets': args.compile_datasets,
        'dataset': args.dataset,
        'execute': bool(args.execute),
        'ok': ok,
        'results': results,
        'surface': args.surface,
    }


def main() -> int:
    args = parse_args()
    payload = run(args)
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding='utf-8')
    print(text, end='')
    return 0 if payload['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
