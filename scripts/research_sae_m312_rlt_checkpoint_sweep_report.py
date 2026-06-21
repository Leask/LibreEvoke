#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-m312-checkpoint-sweep-v1',
)

DEFAULT_RUNS = {
    'base_stageb_best': (
        '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-latentbm25-stageb-v1',
        '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-latentbm25-stageb-v1'
        '-official-latent-bm25-eval',
    ),
    'finalonly_0500_best': (
        '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-latentbm25-stageb'
        '-noharm-smoke-v1',
        '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-latentbm25-stageb'
        '-noharm-smoke-v1-official-latent-bm25-eval',
    ),
    'finalonly_1000_best': (
        '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-latentbm25-stageb'
        '-noharm-finalonly-1500-v1',
        '/home/huoju/leask/runs/ii42-rlt-sae-v1-small-latentbm25-stageb'
        '-noharm-finalonly-1500-v1-official-latent-bm25-eval',
    ),
}

METRICS = ('ndcg@10', 'map@100', 'mrr@20', 'recall@100')
DATASETS = ('scifact', 'nfcorpus', 'fiqa')
POLICIES = ('bm25', 'latent_bm25', 'bm25_latent_bm25_rrf', 'domain_policy')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build an E0 checkpoint-sweep report from m311 outputs.',
    )
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        '--run',
        action='append',
        default=[],
        metavar='LABEL:TRAIN_DIR:EVAL_DIR',
        help='Additional or replacement run. Repeatable.',
    )
    parser.add_argument(
        '--manifest-json',
        action='append',
        default=[],
        type=Path,
        help='Optional JSON artifact containing a top-level manifest object.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print configured runs and artifact existence without writing reports.',
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def extract_manifest(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    manifest = payload.get('manifest') if isinstance(payload, dict) else None
    if not isinstance(manifest, dict):
        manifest = {}
    return {
        'path': str(path),
        **manifest,
    }


def parse_runs(values: list[str]) -> dict[str, tuple[Path, Path]]:
    runs = {
        label: (Path(train), Path(eval_dir))
        for label, (train, eval_dir) in DEFAULT_RUNS.items()
    }
    for value in values:
        parts = value.split(':', 2)
        if len(parts) != 3:
            raise ValueError(
                '--run must be LABEL:TRAIN_DIR:EVAL_DIR, got '
                + repr(value),
            )
        label, train_dir, eval_dir = parts
        runs[label] = (Path(train_dir), Path(eval_dir))
    return runs


def metric_row(metrics: dict[str, float]) -> dict[str, float]:
    return {metric: float(metrics.get(metric, 0.0)) for metric in METRICS}


def extract_training(train_dir: Path) -> dict[str, Any]:
    summary_path = train_dir / 'bm25sae_stageb_summary.json'
    events_path = train_dir / 'events.jsonl'
    summary = read_json(summary_path) if summary_path.exists() else {}
    events = read_events(events_path)
    best_event = summary.get('best_event') or {}
    return {
        'train_dir': str(train_dir),
        'best_path': summary.get('best_path'),
        'best_metric': summary.get('best_metric'),
        'best_step': best_event.get('step'),
        'checkpoint_id': summary.get('checkpoint_id'),
        'elapsed_seconds': summary.get('elapsed_seconds'),
        'experiment_stage': summary.get('experiment_stage'),
        'lineage': summary.get('lineage'),
        'manifest': summary.get('manifest', {}),
        'amp_dtype': summary.get('amp_dtype'),
        'optimizer_fused': summary.get('optimizer_fused'),
        'torch_compile': summary.get('torch_compile'),
        'sae_score_mode': summary.get('sae_score_mode'),
        'event_steps': [event.get('step') for event in events],
        'events': [
            {
                'step': event.get('step'),
                'selection_metric': event.get('selection_metric'),
                'loss': event.get('loss'),
                'loss_final_bm25_noharm': event.get(
                    'loss_final_bm25_noharm',
                ),
                'loss_sae_bm25_noharm': event.get('loss_sae_bm25_noharm'),
                'elapsed_seconds': event.get('elapsed_seconds'),
            }
            for event in events
        ],
    }


def extract_eval(eval_dir: Path) -> dict[str, Any]:
    policy_path = eval_dir / 'policy_sweep' / 'm311_ranking_policy_sweep.json'
    policy = read_json(policy_path) if policy_path.exists() else {}
    datasets: dict[str, Any] = {}
    for dataset in DATASETS:
        path = eval_dir / dataset / 'eval' / 'm311_full_corpus_latent_bm25_eval.json'
        if not path.exists():
            datasets[dataset] = {'missing': str(path)}
            continue
        payload = read_json(path)
        metrics = payload.get('metrics', {})
        diagnostics = payload.get('diagnostics', {})
        latent_diag = diagnostics.get('latent_bm25', {})
        index_diag = diagnostics.get('latent_index', {})
        datasets[dataset] = {
            'metrics': {
                name: metric_row(metrics[name])
                for name in ('bm25', 'latent_bm25', 'bm25_latent_bm25_rrf')
                if name in metrics
            },
            'latent_postings_touched': latent_diag.get('postings_touched'),
            'latent_accumulator_entries': latent_diag.get('accumulator_entries'),
            'latent_elapsed_sec': latent_diag.get('elapsed_sec'),
            'latent_index_postings': index_diag.get('postings'),
            'latent_index_atoms': index_diag.get('atoms'),
            'latent_index_max_df': index_diag.get('max_df'),
            'latent_index_avgdl': index_diag.get('avgdl'),
        }
    noharm_detail = policy.get('noharm_detail', {}).get('domain_policy', {})
    first_positive = noharm_detail.get('first_positive', {})
    already_good = noharm_detail.get('already_good', {})
    noharm = {
        'already_good@10': already_good.get('@10', {}),
        'already_good@20': already_good.get('@20', {}),
        'already_good@100': already_good.get('@100', {}),
        'baseline_top1_relevant_retention': noharm_detail.get(
            'baseline_top1_relevant_retention',
            {},
        ),
        'first_positive_top20': first_positive.get('top20', {}),
        'first_positive_top100': first_positive.get('top100', {}),
    }
    return {
        'eval_dir': str(eval_dir),
        'manifest': policy.get('manifest', {}),
        'metrics': {
            name: metric_row(policy['metrics'][name])
            for name in POLICIES
            if name in policy.get('metrics', {})
        },
        'noharm': noharm,
        'noharm_eligible_policies': policy.get('noharm_eligible_policies', []),
        'per_dataset_delta_vs_bm25': policy.get('per_dataset_delta_vs_bm25', {}),
        'datasets': datasets,
    }


def label_checkpoint_step(label: str) -> int | None:
    match = re.search(r'(?:^|_)step(\d+)(?:_|$)', label)
    if match is None:
        return None
    return int(match.group(1))


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(fmt(value) for value in row) + ' |')
    return '\n'.join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    rows = []
    for label, run in report['runs'].items():
        train = run['training']
        metrics = run['eval']['metrics'].get('domain_policy', {})
        noharm = run['eval']['noharm']
        rows.append([
            label,
            run.get('checkpoint_step') or train.get('best_step'),
            train.get('best_metric'),
            metrics.get('ndcg@10'),
            metrics.get('map@100'),
            metrics.get('mrr@20'),
            metrics.get('recall@100'),
            noharm.get('already_good@10', {}).get('retention'),
            noharm.get('already_good@20', {}).get('retention'),
            noharm.get('baseline_top1_relevant_retention', {}).get('retention'),
            noharm.get('first_positive_top20', {}).get('pass_rate'),
        ])

    parts = [
        '# M312 RLT Checkpoint Sweep',
        '',
        '## Stage1 Manifest Coverage',
        '',
        markdown_table(
            [
                'run',
                'stage',
                'lineage',
                'stage_b_steps',
                'rows',
                'checkpoint_id',
            ],
            [
                [
                    label,
                    (run['training'].get('manifest') or {}).get(
                        'stage',
                        run['training'].get('experiment_stage'),
                    ),
                    (run['training'].get('manifest') or {}).get(
                        'lineage',
                        run['training'].get('lineage'),
                    ),
                    (run['training'].get('manifest') or {}).get('stage_b_steps'),
                    (run['training'].get('manifest') or {}).get(
                        'effective_supervised_rows',
                    ),
                    (run['training'].get('manifest') or {}).get(
                        'checkpoint_id',
                        run['training'].get('checkpoint_id'),
                    ),
                ]
                for label, run in report['runs'].items()
            ],
        ),
        '',
        '## Domain Policy Summary',
        '',
        markdown_table(
            [
                'run',
                'best_step',
                'candidate_metric',
                'ndcg@10',
                'map@100',
                'mrr@20',
                'recall@100',
                'already@10',
                'already@20',
                'top1_ret',
                'fp20_pass',
            ],
            rows,
        ),
        '',
        '## Per-Dataset Latent And RRF',
    ]
    for label, run in report['runs'].items():
        rows = []
        for dataset, payload in run['eval']['datasets'].items():
            metrics = payload.get('metrics', {})
            latent = metrics.get('latent_bm25', {})
            rrf = metrics.get('bm25_latent_bm25_rrf', {})
            bm25 = metrics.get('bm25', {})
            rows.append([
                dataset,
                bm25.get('ndcg@10'),
                latent.get('ndcg@10'),
                latent.get('map@100'),
                latent.get('recall@100'),
                rrf.get('ndcg@10'),
                rrf.get('map@100'),
                rrf.get('recall@100'),
            ])
        parts.extend([
            '',
            f'### {label}',
            '',
            markdown_table(
                [
                    'dataset',
                    'bm25_ndcg',
                    'latent_ndcg',
                    'latent_map',
                    'latent_recall',
                    'rrf_ndcg',
                    'rrf_map',
                    'rrf_recall',
                ],
                rows,
            ),
        ])
    step_labels = {
        run.get('checkpoint_step')
        for run in report['runs'].values()
        if run.get('checkpoint_step') is not None
    }
    expected_steps = {500, 1000, 1500, 2000}
    missing_steps = sorted(expected_steps - step_labels)
    if missing_steps:
        coverage_lines = [
            '- Existing artifacts do not cover all E0 step checkpoints.',
            '- Missing step checkpoints: '
            + ', '.join(f'`step{step}`' for step in missing_steps),
        ]
    else:
        coverage_lines = [
            '- Existing artifacts cover the E0 saved checkpoint sweep: '
            '`step500`, `step1000`, `step1500`, and `step2000`.',
        ]
    parts.extend([
        '',
        '## E0 Coverage',
        '',
        *coverage_lines,
        '',
    ])
    return '\n'.join(parts)


def main() -> int:
    args = parse_args()
    runs = parse_runs(args.run)
    if args.dry_run:
        payload = {
            'runs': {
                label: {
                    'train_dir': str(train_dir),
                    'train_summary_exists': (
                        train_dir / 'bm25sae_stageb_summary.json'
                    ).exists(),
                    'events_exists': (train_dir / 'events.jsonl').exists(),
                    'eval_dir': str(eval_dir),
                    'policy_sweep_exists': (
                        eval_dir
                        / 'policy_sweep'
                        / 'm311_ranking_policy_sweep.json'
                    ).exists(),
                }
                for label, (train_dir, eval_dir) in runs.items()
            },
            'manifest_json': [
                {
                    'path': str(path),
                    'exists': path.exists(),
                }
                for path in args.manifest_json
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    report = {
        'external_manifests': [
            extract_manifest(path)
            for path in args.manifest_json
            if path.exists()
        ],
        'runs': {
            label: {
                'checkpoint_step': label_checkpoint_step(label),
                'training': extract_training(train_dir),
                'eval': extract_eval(eval_dir),
            }
            for label, (train_dir, eval_dir) in runs.items()
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / 'm312_rlt_checkpoint_sweep_report.json', report)
    (args.output_dir / 'm312_rlt_checkpoint_sweep_report.md').write_text(
        render_markdown(report),
        encoding='utf-8',
    )
    print(args.output_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
