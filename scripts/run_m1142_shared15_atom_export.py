#!/usr/bin/env python3
"""Export M1129/M1137 shared15 atom roots for M1142 native replay.

This is a finite orchestration wrapper around
export_m1142_sae_checkpoint_atoms.py.  It does not train, score, or monitor;
it only materializes checkpoint atom JSONL files with a resumable manifest.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared')
DEFAULT_OUTPUT_ROOT = Path('runs/m1142_sae_atom_export_shared15_v1')
DEFAULT_M1129_CHECKPOINT = Path(
    '/Volumes/Betty/Tmp/ii42-m1000/'
    'm1129-shared15-listwise050-control-export-v1/'
    'm1129_shared15_listwise050_control_s1050.pt',
)
DEFAULT_M1137_CHECKPOINT = Path(
    '/Volumes/Betty/Tmp/ii42-m1000/'
    'm1137-dual-gamma-shared15-v1/'
    'm1137_dual_gamma_shared15_s1050.pt',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Finite shared15 atom export for M1142.',
    )
    parser.add_argument('--dataset-root', type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--m1129-checkpoint', type=Path, default=DEFAULT_M1129_CHECKPOINT)
    parser.add_argument('--m1137-checkpoint', type=Path, default=DEFAULT_M1137_CHECKPOINT)
    parser.add_argument('--datasets', default='')
    parser.add_argument('--device', default='mps')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--progress-every', type=int, default=500)
    parser.add_argument('--skip-ready', action='store_true')
    parser.add_argument('--trust-remote-code', action='store_true')
    return parser.parse_args()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(',') if item.strip()]


def count_lines(path: Path) -> int:
    with path.open('rb') as handle:
        return sum(1 for _ in handle)


def output_ready(path: Path, expected_rows: int) -> bool:
    return path.exists() and count_lines(path) == expected_rows


def dataset_names(root: Path, selected: str) -> list[str]:
    explicit = parse_csv(selected)
    if explicit:
        return explicit
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir()
        and (path / 'documents.jsonl').exists()
        and (path / 'queries.jsonl').exists()
    )


def run_export(
    *,
    args: argparse.Namespace,
    checkpoint: Path,
    input_path: Path,
    output_path: Path,
    split: str,
) -> None:
    command = [
        sys.executable,
        str(REPO_ROOT / 'scripts/export_m1142_sae_checkpoint_atoms.py'),
        '--checkpoint',
        str(checkpoint),
        '--input',
        str(input_path),
        '--output',
        str(output_path),
        '--split',
        split,
        '--device',
        args.device,
        '--batch-size',
        str(args.batch_size),
        '--progress-every',
        str(args.progress_every),
    ]
    if args.trust_remote_code:
        command.append('--trust-remote-code')
    print('+', ' '.join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def main() -> int:
    args = parse_args()
    runs = [
        ('m1129', args.m1129_checkpoint),
        ('m1137', args.m1137_checkpoint),
    ]
    started = time.time()
    manifest_path = args.output_root / 'manifest.json'
    rows: list[dict[str, Any]] = []
    args.output_root.mkdir(parents=True, exist_ok=True)
    for dataset in dataset_names(args.dataset_root, args.datasets):
        for run_name, checkpoint in runs:
            for split, file_name in (
                ('doc', 'documents.jsonl'),
                ('query', 'queries.jsonl'),
            ):
                input_path = args.dataset_root / dataset / file_name
                output_name = file_name.replace('.jsonl', '.p1_atoms.jsonl')
                output_path = args.output_root / run_name / dataset / output_name
                expected_rows = count_lines(input_path)
                row = {
                    'checkpoint': str(checkpoint),
                    'dataset': dataset,
                    'expected_rows': expected_rows,
                    'input': str(input_path),
                    'output': str(output_path),
                    'run': run_name,
                    'split': split,
                    'status': 'pending',
                }
                if args.skip_ready and output_ready(output_path, expected_rows):
                    row['actual_rows'] = expected_rows
                    row['status'] = 'skipped_ready'
                    rows.append(row)
                    write_manifest(manifest_path, {
                        'created_at_unix': started,
                        'rows': rows,
                        'schema': 'm1142_shared15_atom_export_manifest_v1',
                        'updated_at_unix': time.time(),
                    })
                    continue
                run_export(
                    args=args,
                    checkpoint=checkpoint,
                    input_path=input_path,
                    output_path=output_path,
                    split=split,
                )
                actual_rows = count_lines(output_path)
                row['actual_rows'] = actual_rows
                row['status'] = (
                    'ok' if actual_rows == expected_rows else 'row_mismatch'
                )
                rows.append(row)
                write_manifest(manifest_path, {
                    'created_at_unix': started,
                    'rows': rows,
                    'schema': 'm1142_shared15_atom_export_manifest_v1',
                    'updated_at_unix': time.time(),
                })
                if row['status'] != 'ok':
                    raise RuntimeError(row)
    write_manifest(manifest_path, {
        'created_at_unix': started,
        'rows': rows,
        'schema': 'm1142_shared15_atom_export_manifest_v1',
        'status': 'ok',
        'updated_at_unix': time.time(),
    })
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
