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
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_m54/checkpoints')
    / 'm54-e2-clean-text_atom_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m55/stage-b-anchor-smoke'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M55 Stage-B ranking with teacher-shape anchoring.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=['scifact', 'nfcorpus'])
    parser.add_argument('--train-datasets', nargs='+', default=None)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=1.0e-4)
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
            'elapsed_seconds': 0.0,
            'executed': False,
            'returncode': None,
        }
    print(f'RUN {rendered}', flush=True)
    completed = subprocess.run(command, check=False)
    return {
        'command': rendered,
        'elapsed_seconds': time.perf_counter() - started,
        'executed': True,
        'returncode': completed.returncode,
    }


def python_command(script: str) -> list[str]:
    return [sys.executable, str(REPO_ROOT / 'scripts' / script)]


def eval_command(
    args: argparse.Namespace,
    *,
    checkpoint: Path,
    output_name: str,
) -> list[str]:
    return [
        *python_command('research_sae_text_atom_eval_checkpoint.py'),
        '--checkpoint',
        str(checkpoint),
        '--data-root',
        str(args.data_root),
        '--datasets',
        *args.datasets,
        '--output-dir',
        str(args.output_dir / output_name),
        '--teacher-run',
        args.teacher_run,
        '--doc-active-dims',
        '128',
        '--query-active-dims',
        '96',
        '--batch-size',
        str(args.batch_size),
        '--student-sae-weight-grid',
        '0.25',
        '0.5',
        '0.75',
        '1.0',
        '--device',
        args.device,
    ]


def fidelity_command(args: argparse.Namespace, *, checkpoint: Path) -> list[str]:
    return [
        *python_command('research_sae_text_atom_fidelity.py'),
        '--checkpoint',
        str(checkpoint),
        '--data-root',
        str(args.data_root / args.datasets[0]),
        '--teacher-run',
        args.teacher_run,
        '--output-dir',
        str(args.output_dir / 'fidelity-first-dataset'),
        '--doc-active-dims',
        '128',
        '--query-active-dims',
        '96',
        '--batch-size',
        str(args.batch_size),
        '--device',
        args.device,
        '--neighborhood-sample-queries',
        '100',
        '--neighborhood-top-k',
        '100',
    ]


def train_command(args: argparse.Namespace) -> list[str]:
    train_datasets = args.train_datasets or args.datasets
    return [
        *python_command('research_sae_text_atom_train.py'),
        '--data-root',
        str(args.data_root),
        '--datasets',
        *args.datasets,
        '--train-datasets',
        *train_datasets,
        '--output-dir',
        str(args.output_dir / 'stage-b-anchor-train'),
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
        '0.55',
        '--negative-dims',
        '512',
        '--support-ranking-loss-weight',
        '0.08',
        '--support-ranking-negative-dims',
        '64',
        '--support-ranking-margin',
        '0.20',
        '--value-loss-weight',
        '3.0',
        '--pos-weight',
        '28.0',
        '--retrieval-loss-weight',
        '0.04',
        '--retrieval-batch-size',
        '8',
        '--max-retrieval-pairs',
        '20000',
        '--hard-negative-k',
        '16',
        '--listwise-teacher-loss-weight',
        '0.08',
        '--listwise-teacher-positive-k',
        '10',
        '--listwise-teacher-negative-k',
        '24',
        '--listwise-teacher-sae-negative-k',
        '8',
        '--listwise-teacher-batch-size',
        '8',
        '--listwise-teacher-temperature',
        '0.20',
        '--coverage-teacher-loss-weight',
        '0.10',
        '--coverage-teacher-positive-k',
        '10',
        '--coverage-teacher-bm25-negative-k',
        '24',
        '--coverage-teacher-dense-negative-k',
        '24',
        '--coverage-teacher-sae-negative-k',
        '8',
        '--coverage-teacher-batch-size',
        '8',
        '--soft-topk-recall-loss-weight',
        '0.10',
        '--soft-topk-recall-docs',
        '10',
        '--soft-topk-recall-temperature',
        '0.30',
        '--candidate-budget-loss-weight',
        '0.08',
        '--candidate-budget-top-dims',
        '8',
        '--candidate-budget-margin',
        '0.20',
        '--asymmetric-active-loss-weight',
        '0.05',
        '--asymmetric-query-active-dims',
        '96',
        '--asymmetric-doc-active-dims',
        '128',
        '--candidate-exposure-loss-weight',
        '0.001',
        '--candidate-exposure-safe-dense-k',
        '10',
        '--candidate-exposure-query-dims',
        '8',
        '--candidate-exposure-doc-dims',
        '128',
        '--fanout-loss-weight',
        '0.002',
        '--student-sae-weight',
        '0.5',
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
    trained_checkpoint = (
        args.output_dir / 'stage-b-anchor-train' / 'text_atom_student.pt'
    )
    commands = [
        eval_command(
            args,
            checkpoint=args.checkpoint,
            output_name='baseline-eval',
        ),
        train_command(args),
        eval_command(
            args,
            checkpoint=trained_checkpoint,
            output_name='stage-b-anchor-eval',
        ),
        fidelity_command(args, checkpoint=trained_checkpoint),
    ]
    rows = []
    for command in commands:
        row = run_command(command, execute=args.execute)
        rows.append(row)
        if row['executed'] and row['returncode'] != 0:
            write_json(args.output_dir / 'm55_flow_run.json', {'steps': rows})
            return int(row['returncode'])
    payload = {
        'checkpoint': str(args.checkpoint),
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'datasets': args.datasets,
        'execute': args.execute,
        'output_dir': str(args.output_dir),
        'steps': rows,
        'teacher_run': args.teacher_run,
        'trained_checkpoint': str(trained_checkpoint),
    }
    write_json(args.output_dir / 'm55_flow_run.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
