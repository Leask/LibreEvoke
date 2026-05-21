#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared')
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / 'results/sae/text-atoms'
    / 'm22-token-lse-tokenchar-h256-asym96-budget8-five'
    / 'text_atom_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m53/refined-flow-smoke'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run the M53 refined text-to-atoms training flow.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=['scifact', 'nfcorpus'],
    )
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=5.0e-4)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--execute', action='store_true')
    return parser.parse_args()


def shell_join(command: list[str]) -> str:
    return ' '.join(shlex.quote(part) for part in command)


def run_command(command: list[str], *, execute: bool) -> dict[str, Any]:
    started = time.perf_counter()
    rendered = shell_join(command)
    if not execute:
        return {
            'command': rendered,
            'returncode': None,
            'elapsed_seconds': 0.0,
            'executed': False,
        }
    print(f'RUN {rendered}', flush=True)
    completed = subprocess.run(command, check=False)
    return {
        'command': rendered,
        'returncode': completed.returncode,
        'elapsed_seconds': time.perf_counter() - started,
        'executed': True,
    }


def python_command(script: str) -> list[str]:
    return [sys.executable, str(REPO_ROOT / 'scripts' / script)]


def baseline_eval_command(args: argparse.Namespace) -> list[str]:
    return [
        *python_command('research_sae_text_atom_eval_checkpoint.py'),
        '--checkpoint',
        str(args.checkpoint),
        '--data-root',
        str(args.data_root),
        '--datasets',
        *args.datasets,
        '--output-dir',
        str(args.output_dir / 'baseline-eval'),
        '--teacher-run',
        args.teacher_run,
        '--doc-active-dims',
        '128',
        '--query-active-dims',
        '96',
        '--student-sae-weight-grid',
        '0.25',
        '0.5',
        '0.75',
        '1.0',
        '--device',
        args.device,
    ]


def refined_train_command(args: argparse.Namespace) -> list[str]:
    return [
        *python_command('research_sae_text_atom_train.py'),
        '--data-root',
        str(args.data_root),
        '--datasets',
        *args.datasets,
        '--train-datasets',
        *args.datasets,
        '--output-dir',
        str(args.output_dir / 'refined-finetune'),
        '--teacher-run',
        args.teacher_run,
        '--init-checkpoint',
        str(args.checkpoint),
        '--latent-dims',
        '8192',
        '--student-active-dims',
        '64',
        '--student-doc-active-dims',
        '128',
        '--student-query-active-dims',
        '96',
        '--max-vocab',
        '120000',
        '--max-tokens',
        '160',
        '--feature-mode',
        'token_char',
        '--hidden-dim',
        '256',
        '--encoder-mode',
        'token_lse',
        '--epochs',
        str(args.epochs),
        '--batch-size',
        str(args.batch_size),
        '--learning-rate',
        str(args.learning_rate),
        '--support-loss-mode',
        'sampled',
        '--support-loss-weight',
        '0.35',
        '--negative-dims',
        '512',
        '--support-ranking-loss-weight',
        '0.10',
        '--support-ranking-negative-dims',
        '64',
        '--value-loss-weight',
        '2.0',
        '--pos-weight',
        '24.0',
        '--coverage-teacher-loss-weight',
        '0.25',
        '--soft-topk-recall-loss-weight',
        '0.35',
        '--soft-topk-recall-docs',
        '10',
        '--soft-topk-recall-temperature',
        '0.25',
        '--coverage-teacher-positive-k',
        '10',
        '--coverage-teacher-bm25-negative-k',
        '32',
        '--coverage-teacher-dense-negative-k',
        '32',
        '--coverage-teacher-sae-negative-k',
        '16',
        '--coverage-teacher-batch-size',
        '8',
        '--candidate-budget-loss-weight',
        '0.20',
        '--candidate-budget-top-dims',
        '8',
        '--asymmetric-active-loss-weight',
        '0.20',
        '--asymmetric-query-active-dims',
        '96',
        '--asymmetric-doc-active-dims',
        '128',
        '--candidate-exposure-loss-weight',
        '0.002',
        '--candidate-exposure-safe-dense-k',
        '10',
        '--candidate-exposure-query-dims',
        '8',
        '--candidate-exposure-doc-dims',
        '128',
        '--fanout-loss-weight',
        '0.002',
        '--student-sae-weight',
        '0.75',
        '--student-sae-weight-grid',
        '0.25',
        '0.5',
        '0.75',
        '1.0',
        '--top-k',
        '100',
        '--device',
        args.device,
    ]


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    commands = [
        baseline_eval_command(args),
        refined_train_command(args),
    ]
    rows = []
    for command in commands:
        row = run_command(command, execute=args.execute)
        rows.append(row)
        if row['executed'] and row['returncode'] != 0:
            write_json(args.output_dir / 'm53_flow_run.json', {'steps': rows})
            return int(row['returncode'])
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'datasets': args.datasets,
        'teacher_run': args.teacher_run,
        'checkpoint': str(args.checkpoint),
        'output_dir': str(args.output_dir),
        'execute': args.execute,
        'steps': rows,
    }
    write_json(args.output_dir / 'm53_flow_run.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
