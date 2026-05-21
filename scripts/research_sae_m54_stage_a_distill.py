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
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m54/stage-a-distill-smoke'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M54 Stage-A teacher-shape distillation smoke.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=['scifact', 'nfcorpus'])
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=4.0e-4)
    parser.add_argument(
        '--scratch-learning-rate',
        type=float,
        default=2.0e-3,
        help='Learning rate for the from-scratch B arm.',
    )
    parser.add_argument('--device', default='mps')
    parser.add_argument(
        '--ab-test',
        action='store_true',
        help='Run A: init checkpoint and B: from scratch under the same loss.',
    )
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


def eval_command(args: argparse.Namespace, *, checkpoint: Path, name: str) -> list[str]:
    return [
        *python_command('research_sae_text_atom_eval_checkpoint.py'),
        '--checkpoint',
        str(checkpoint),
        '--data-root',
        str(args.data_root),
        '--datasets',
        *args.datasets,
        '--output-dir',
        str(args.output_dir / name),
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


def train_command(
    args: argparse.Namespace,
    *,
    output_name: str,
    init_checkpoint: bool,
) -> list[str]:
    command = [
        *python_command('research_sae_text_atom_train.py'),
        '--data-root',
        str(args.data_root),
        '--datasets',
        *args.datasets,
        '--train-datasets',
        *args.datasets,
        '--output-dir',
        str(args.output_dir / output_name),
        '--teacher-run',
        args.teacher_run,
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
        str(args.learning_rate if init_checkpoint else args.scratch_learning_rate),
        '--support-loss-mode',
        'sampled',
        '--support-loss-weight',
        '0.80',
        '--negative-dims',
        '512',
        '--support-ranking-loss-weight',
        '0.10',
        '--support-ranking-negative-dims',
        '64',
        '--support-ranking-margin',
        '0.20',
        '--value-loss-weight',
        '4.0',
        '--pos-weight',
        '28.0',
        '--coverage-teacher-loss-weight',
        '0.0',
        '--soft-topk-recall-loss-weight',
        '0.08',
        '--soft-topk-recall-docs',
        '10',
        '--soft-topk-recall-temperature',
        '0.30',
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
        '--candidate-budget-loss-weight',
        '0.04',
        '--candidate-budget-top-dims',
        '8',
        '--candidate-budget-margin',
        '0.20',
        '--asymmetric-active-loss-weight',
        '0.0',
        '--candidate-exposure-loss-weight',
        '0.0005',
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
    if init_checkpoint:
        checkpoint_args = ['--init-checkpoint', str(args.checkpoint)]
        insert_at = command.index('--latent-dims')
        command[insert_at:insert_at] = checkpoint_args
    return command


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    commands = [
        eval_command(args, checkpoint=args.checkpoint, name='baseline-eval'),
        train_command(
            args,
            output_name='arm-a-init-distill-train',
            init_checkpoint=True,
        ),
        eval_command(
            args,
            checkpoint=(
                args.output_dir
                / 'arm-a-init-distill-train'
                / 'text_atom_student.pt'
            ),
            name='arm-a-init-distill-eval',
        ),
    ]
    if args.ab_test:
        commands.extend(
            [
                train_command(
                    args,
                    output_name='arm-b-scratch-distill-train',
                    init_checkpoint=False,
                ),
                eval_command(
                    args,
                    checkpoint=(
                        args.output_dir
                        / 'arm-b-scratch-distill-train'
                        / 'text_atom_student.pt'
                    ),
                    name='arm-b-scratch-distill-eval',
                ),
            ]
        )
    rows = []
    for command in commands:
        row = run_command(command, execute=args.execute)
        rows.append(row)
        if row['executed'] and row['returncode'] != 0:
            write_json(args.output_dir / 'm54_flow_run.json', {'steps': rows})
            return int(row['returncode'])
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'datasets': args.datasets,
        'teacher_run': args.teacher_run,
        'checkpoint': str(args.checkpoint),
        'ab_test': args.ab_test,
        'arm_a_checkpoint': str(
            args.output_dir
            / 'arm-a-init-distill-train'
            / 'text_atom_student.pt'
        ),
        'arm_b_checkpoint': str(
            args.output_dir
            / 'arm-b-scratch-distill-train'
            / 'text_atom_student.pt'
        ) if args.ab_test else None,
        'output_dir': str(args.output_dir),
        'execute': args.execute,
        'steps': rows,
    }
    write_json(args.output_dir / 'm54_flow_run.json', payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
