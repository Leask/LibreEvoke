#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from research_sae_common import ensure_dir, write_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path('/Volumes/Betty/Tmp/psql_bm25s_sae_beir15_shared')
DEFAULT_CHECKPOINT = (
    Path('/Volumes/Betty/Tmp/psql_bm25s_sae_m54/checkpoints')
    / 'm54-e2-clean-text_atom_student.pt'
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'results/sae/m57/stage-b-widen-campaign'
DEFAULT_DATASETS = ['scifact', 'nfcorpus', 'fiqa', 'scidocs']


@dataclass(frozen=True)
class Variant:
    name: str
    support: float
    support_rank: float
    value: float
    retrieval: float
    listwise: float
    coverage: float
    soft_topk: float
    budget: float
    asym: float
    exposure: float
    fanout: float
    learning_rate: float


VARIANTS = {
    'safe_anchor': Variant(
        name='safe_anchor',
        support=0.75,
        support_rank=0.10,
        value=4.00,
        retrieval=0.010,
        listwise=0.020,
        coverage=0.025,
        soft_topk=0.025,
        budget=0.020,
        asym=0.010,
        exposure=0.0005,
        fanout=0.002,
        learning_rate=5.0e-5,
    ),
    'shape_lock': Variant(
        name='shape_lock',
        support=0.90,
        support_rank=0.12,
        value=5.00,
        retrieval=0.006,
        listwise=0.012,
        coverage=0.016,
        soft_topk=0.016,
        budget=0.012,
        asym=0.006,
        exposure=0.0005,
        fanout=0.0025,
        learning_rate=4.0e-5,
    ),
    'rank_mid': Variant(
        name='rank_mid',
        support=0.70,
        support_rank=0.10,
        value=3.50,
        retrieval=0.020,
        listwise=0.040,
        coverage=0.050,
        soft_topk=0.050,
        budget=0.040,
        asym=0.020,
        exposure=0.0008,
        fanout=0.002,
        learning_rate=6.0e-5,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run M57 Stage-B widening campaign variants.',
    )
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--train-datasets', nargs='+', default=None)
    parser.add_argument('--teacher-run', default='shared_sae_8192_64')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='mps')
    parser.add_argument(
        '--variants',
        nargs='+',
        default=['safe_anchor', 'shape_lock', 'rank_mid'],
        choices=sorted(VARIANTS),
    )
    parser.add_argument(
        '--summarize-only',
        action='store_true',
        help='Only summarize completed baseline/variant outputs.',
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
    output_dir: Path,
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
        str(output_dir),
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


def fidelity_command(
    args: argparse.Namespace,
    *,
    checkpoint: Path,
    output_dir: Path,
) -> list[str]:
    return [
        *python_command('research_sae_text_atom_fidelity.py'),
        '--checkpoint',
        str(checkpoint),
        '--data-root',
        str(args.data_root / args.datasets[0]),
        '--teacher-run',
        args.teacher_run,
        '--output-dir',
        str(output_dir),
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


def train_command(args: argparse.Namespace, *, variant: Variant) -> list[str]:
    train_datasets = args.train_datasets or args.datasets
    output_dir = args.output_dir / variant.name / 'train'
    return [
        *python_command('research_sae_text_atom_train.py'),
        '--data-root',
        str(args.data_root),
        '--datasets',
        *args.datasets,
        '--train-datasets',
        *train_datasets,
        '--output-dir',
        str(output_dir),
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
        str(variant.learning_rate),
        '--support-loss-mode',
        'sampled',
        '--support-loss-weight',
        str(variant.support),
        '--negative-dims',
        '512',
        '--support-ranking-loss-weight',
        str(variant.support_rank),
        '--support-ranking-negative-dims',
        '64',
        '--support-ranking-margin',
        '0.20',
        '--value-loss-weight',
        str(variant.value),
        '--pos-weight',
        '28.0',
        '--retrieval-loss-weight',
        str(variant.retrieval),
        '--retrieval-batch-size',
        '8',
        '--max-retrieval-pairs',
        '30000',
        '--hard-negative-k',
        '16',
        '--listwise-teacher-loss-weight',
        str(variant.listwise),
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
        str(variant.coverage),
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
        str(variant.soft_topk),
        '--soft-topk-recall-docs',
        '10',
        '--soft-topk-recall-temperature',
        '0.30',
        '--candidate-budget-loss-weight',
        str(variant.budget),
        '--candidate-budget-top-dims',
        '8',
        '--candidate-budget-margin',
        '0.20',
        '--asymmetric-active-loss-weight',
        str(variant.asym),
        '--asymmetric-query-active-dims',
        '96',
        '--asymmetric-doc-active-dims',
        '128',
        '--candidate-exposure-loss-weight',
        str(variant.exposure),
        '--candidate-exposure-safe-dense-k',
        '10',
        '--candidate-exposure-query-dims',
        '8',
        '--candidate-exposure-doc-dims',
        '128',
        '--fanout-loss-weight',
        str(variant.fanout),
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


def load_eval(path: Path) -> dict[str, Any]:
    return json.loads((path / 'checkpoint_eval_matrix.json').read_text())


def best_student(means: dict[str, dict[str, float]]) -> dict[str, tuple[str, float]]:
    out: dict[str, tuple[str, float]] = {}
    for metric in ['recall@100', 'mrr@20', 'ndcg@10', 'map@100']:
        out[metric] = max(
            (
                (source, row[metric])
                for source, row in means.items()
                if source.startswith('bm25_student_atoms')
            ),
            key=lambda item: item[1],
        )
    return out


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    rows = []
    baseline_eval_dir = args.output_dir / 'baseline-eval'
    baseline_fidelity_dir = args.output_dir / 'baseline-fidelity'
    if baseline_eval_dir.exists():
        matrix = load_eval(baseline_eval_dir)
        run = next(iter(matrix['runs'].values()))
        fidelity = load_optional_fidelity(baseline_fidelity_dir)
        rows.append(make_summary_row('baseline', run['means'], fidelity))
    for name in args.variants:
        eval_dir = args.output_dir / name / 'eval'
        fidelity_dir = args.output_dir / name / 'fidelity'
        if not eval_dir.exists():
            continue
        matrix = load_eval(eval_dir)
        run = next(iter(matrix['runs'].values()))
        fidelity = load_optional_fidelity(fidelity_dir)
        rows.append(make_summary_row(name, run['means'], fidelity))
    payload = {
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'checkpoint': str(args.checkpoint),
        'datasets': args.datasets,
        'rows': rows,
        'variants': args.variants,
    }
    write_json(args.output_dir / 'm57_campaign_summary.json', payload)
    render_summary_markdown(payload, args.output_dir / 'm57_campaign_summary.md')
    return payload


def load_optional_fidelity(path: Path) -> dict[str, Any] | None:
    fidelity_path = path / 'teacher_fidelity.json'
    if not fidelity_path.exists():
        return None
    return json.loads(fidelity_path.read_text())


def make_summary_row(
    name: str,
    means: dict[str, dict[str, float]],
    fidelity: dict[str, Any] | None,
) -> dict[str, Any]:
    best = best_student(means)
    row: dict[str, Any] = {
        'name': name,
        'best': {
            metric: {'source': source, 'value': value}
            for metric, (source, value) in best.items()
        },
    }
    if fidelity is not None:
        row['fidelity'] = {
            'docs_recall': fidelity['docs']['mean_teacher_recall'],
            'queries_recall': fidelity['queries']['mean_teacher_recall'],
            'docs_jaccard': fidelity['docs']['mean_jaccard'],
            'queries_jaccard': fidelity['queries']['mean_jaccard'],
            'neighborhood_recall': fidelity.get('neighborhood_overlap', {})
            .get('pure_sae', {})
            .get('mean_teacher_recall', 0.0),
        }
    return row


def render_summary_markdown(payload: dict[str, Any], output_path: Path) -> None:
    lines = [
        '# M57 Stage-B Widen Campaign Summary',
        '',
        f"- `checkpoint`: `{payload['checkpoint']}`",
        f"- `datasets`: `{', '.join(payload['datasets'])}`",
        '',
        '## Ranking',
        '',
        '| Run | Best Recall | Recall@100 | Best MRR | MRR@20 | Best NDCG | NDCG@10 | Best MAP | MAP@100 |',
        '| --- | --- | ---: | --- | ---: | --- | ---: | --- | ---: |',
    ]
    for row in payload['rows']:
        best = row['best']
        lines.append(
            f"| `{row['name']}` | `{best['recall@100']['source']}` | "
            f"{best['recall@100']['value']:.6f} | "
            f"`{best['mrr@20']['source']}` | {best['mrr@20']['value']:.6f} | "
            f"`{best['ndcg@10']['source']}` | "
            f"{best['ndcg@10']['value']:.6f} | "
            f"`{best['map@100']['source']}` | {best['map@100']['value']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## First-Dataset Fidelity',
            '',
            '| Run | Docs Recall | Queries Recall | Docs Jaccard | Queries Jaccard | Neighborhood Recall |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ]
    )
    for row in payload['rows']:
        fidelity = row.get('fidelity')
        if not fidelity:
            continue
        lines.append(
            f"| `{row['name']}` | {fidelity['docs_recall']:.6f} | "
            f"{fidelity['queries_recall']:.6f} | "
            f"{fidelity['docs_jaccard']:.6f} | "
            f"{fidelity['queries_jaccard']:.6f} | "
            f"{fidelity['neighborhood_recall']:.6f} |"
        )
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    if args.summarize_only:
        payload = summarize(args)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    commands = [
        eval_command(
            args,
            checkpoint=args.checkpoint,
            output_dir=args.output_dir / 'baseline-eval',
        ),
        fidelity_command(
            args,
            checkpoint=args.checkpoint,
            output_dir=args.output_dir / 'baseline-fidelity',
        ),
    ]
    for name in args.variants:
        variant = VARIANTS[name]
        train_dir = args.output_dir / name / 'train'
        checkpoint = train_dir / 'text_atom_student.pt'
        commands.extend(
            [
                train_command(args, variant=variant),
                eval_command(
                    args,
                    checkpoint=checkpoint,
                    output_dir=args.output_dir / name / 'eval',
                ),
                fidelity_command(
                    args,
                    checkpoint=checkpoint,
                    output_dir=args.output_dir / name / 'fidelity',
                ),
            ]
        )
    rows = []
    for command in commands:
        row = run_command(command, execute=args.execute)
        rows.append(row)
        if row['executed'] and row['returncode'] != 0:
            write_json(args.output_dir / 'm57_campaign_run.json', {'steps': rows})
            return int(row['returncode'])
    payload = {
        'checkpoint': str(args.checkpoint),
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'datasets': args.datasets,
        'execute': args.execute,
        'output_dir': str(args.output_dir),
        'steps': rows,
        'teacher_run': args.teacher_run,
        'variants': args.variants,
    }
    write_json(args.output_dir / 'm57_campaign_run.json', payload)
    if args.execute:
        summarize(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
