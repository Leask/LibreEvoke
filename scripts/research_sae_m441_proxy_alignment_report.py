#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DATASETS = ('scifact', 'nfcorpus', 'fiqa')
RUNS = ('m428a', 'm437a', 'm438a', 'm440f')
MAIN_POLICY = 'lin_latent1_bm250p75_sae1'
METRICS = ('ndcg@10', 'mrr@20', 'map@100', 'recall@100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize M441 candidate/full-surface proxy alignment.',
    )
    parser.add_argument(
        '--runs-root',
        type=Path,
        default=Path('/home/huoju/leask/runs'),
    )
    parser.add_argument(
        '--train-surface-root',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/'
            'ii42-rlt-sae-q1-m441-train-surface-proxy-v1',
        ),
    )
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/'
            'ii42-rlt-sae-q1-m441-train-surface-proxy-v1/'
            'm441_proxy_alignment_summary.json',
        ),
    )
    parser.add_argument(
        '--output-md',
        type=Path,
        default=Path(
            '/home/huoju/leask/runs/'
            'ii42-rlt-sae-q1-m441-train-surface-proxy-v1/'
            'm441_proxy_alignment_summary.md',
        ),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def candidate_summary_paths(runs_root: Path) -> dict[str, Path]:
    return {
        'm428a': (
            runs_root
            / 'ii42-rlt-sae-q1-m428a-m427a-q64d96-m310aligned-base-recover-b500-v1'
            / 'bm25sae_stageb_summary.json'
        ),
        'm437a': (
            runs_root
            / 'ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-b500-v1'
            / 'bm25sae_stageb_summary.json'
        ),
        'm438a': (
            runs_root
            / 'ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-b500-v1'
            / 'bm25sae_stageb_summary.json'
        ),
        'm440f': (
            runs_root
            / 'ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-b500-v1'
            / 'bm25sae_stageb_summary.json'
        ),
    }


def official_surface_roots(runs_root: Path) -> dict[str, Path]:
    return {
        'm428a': (
            runs_root
            / 'ii42-rlt-sae-q1-m431a-m428a-m310style-q64d96-surface-v1'
        ),
        'm437a': (
            runs_root
            / 'ii42-rlt-sae-q1-m437a-m428a-wide-policy-pairs-lrp05-m310style-surface-v1'
        ),
        'm438a': (
            runs_root
            / 'ii42-rlt-sae-q1-m438a-m428a-wide-policy-pairs-ndcggap-m310style-surface-diagnostic-v1'
        ),
        'm440f': (
            runs_root
            / 'ii42-rlt-sae-q1-m440f-m428a-failureonly-policy-pairs-ndcggap-m310style-surface-v1'
        ),
    }


def read_candidate(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    event = payload['best_event']
    metrics = event['eval']['all']['bm25_sae_model']
    mrr = float(metrics['mrr@20'])
    hit = float(metrics['hit@20'])
    return {
        'path': str(path),
        'step': int(event.get('step') or 0),
        'mrr@20': mrr,
        'hit@20': hit,
        'selection': mrr + hit,
    }


def read_surface_file(path: Path) -> dict[str, float]:
    metrics = read_json(path)['metrics'][MAIN_POLICY]
    return {name: float(metrics[name]) for name in METRICS}


def read_surface_root(root: Path, *, suffix: str) -> dict[str, Any]:
    by_dataset: dict[str, dict[str, float]] = {}
    missing: list[str] = []
    sources: dict[str, str] = {}
    for dataset in DATASETS:
        surface_root = root / f'{dataset}_{suffix}'
        path = surface_root / 'cache_hit' / 'm310_eval.json'
        if not path.exists():
            path = surface_root / 'cache_miss' / 'm310_eval.json'
        if not path.exists():
            missing.append(str(surface_root))
            continue
        by_dataset[dataset] = read_surface_file(path)
        sources[dataset] = str(path)
    average = average_metrics(by_dataset)
    return {
        'root': str(root),
        'by_dataset': by_dataset,
        'average': average,
        'complete': not missing and len(by_dataset) == len(DATASETS),
        'missing': missing,
        'sources': sources,
    }


def average_metrics(rows: dict[str, dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    output: dict[str, float] = {}
    for name in METRICS:
        values = [row[name] for row in rows.values()]
        output[name] = sum(values) / len(values)
    return output


def rank_desc(values: dict[str, float]) -> list[str]:
    return sorted(values, key=lambda key: (-values[key], key))


def pairwise_agreement(
    left_values: dict[str, float],
    right_values: dict[str, float],
) -> dict[str, Any]:
    keys = sorted(set(left_values) & set(right_values))
    total = 0
    agree = 0
    ties = 0
    disagreements: list[dict[str, Any]] = []
    for index, a in enumerate(keys):
        for b in keys[index + 1:]:
            left_delta = left_values[a] - left_values[b]
            right_delta = right_values[a] - right_values[b]
            if left_delta == 0.0 or right_delta == 0.0:
                ties += 1
                continue
            total += 1
            if (left_delta > 0) == (right_delta > 0):
                agree += 1
            else:
                disagreements.append(
                    {
                        'a': a,
                        'b': b,
                        'left_delta': left_delta,
                        'right_delta': right_delta,
                    },
                )
    return {
        'agree': agree,
        'total': total,
        'agreement': (agree / total) if total else None,
        'ties': ties,
        'disagreements': disagreements,
    }


def format_float(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.12f}'
    return str(value)


def render_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(format_float(value) for value in row) + ' |')
    return lines


def build_summary(args: argparse.Namespace) -> dict[str, Any]:
    candidate_paths = candidate_summary_paths(args.runs_root)
    official_roots = official_surface_roots(args.runs_root)
    runs: dict[str, dict[str, Any]] = {}
    for run_name in RUNS:
        train_surface = read_surface_root(
            args.train_surface_root / run_name,
            suffix='q64d96_train_surface',
        )
        official_surface = read_surface_root(
            official_roots[run_name],
            suffix='q64d96_surface',
        )
        runs[run_name] = {
            'candidate': read_candidate(candidate_paths[run_name]),
            'official_surface': official_surface,
            'train_surface': train_surface,
        }

    candidate_selection = {
        run: rows['candidate']['selection']
        for run, rows in runs.items()
    }
    official_ndcg = {
        run: rows['official_surface']['average']['ndcg@10']
        for run, rows in runs.items()
        if rows['official_surface']['complete']
    }
    train_ndcg = {
        run: rows['train_surface']['average']['ndcg@10']
        for run, rows in runs.items()
        if rows['train_surface']['complete']
    }

    return {
        'main_policy': MAIN_POLICY,
        'runs': runs,
        'rankings': {
            'candidate_selection': rank_desc(candidate_selection),
            'official_surface_ndcg': rank_desc(official_ndcg),
            'train_surface_ndcg': rank_desc(train_ndcg) if train_ndcg else [],
        },
        'pairwise_alignment': {
            'candidate_vs_official_ndcg': pairwise_agreement(
                candidate_selection,
                official_ndcg,
            ),
            'train_ndcg_vs_official_ndcg': pairwise_agreement(
                train_ndcg,
                official_ndcg,
            ) if train_ndcg else None,
        },
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = ['# M441 Proxy Alignment Summary', '']
    lines.extend([
        f"- Main policy: `{summary['main_policy']}`",
        f"- Candidate ranking: `{summary['rankings']['candidate_selection']}`",
        f"- Official NDCG ranking: `{summary['rankings']['official_surface_ndcg']}`",
        f"- Train NDCG ranking: `{summary['rankings']['train_surface_ndcg']}`",
        '',
    ])

    candidate_rows = []
    official_rows = []
    train_rows = []
    for run_name in RUNS:
        row = summary['runs'][run_name]
        candidate = row['candidate']
        candidate_rows.append([
            run_name,
            candidate['step'],
            candidate['selection'],
            candidate['mrr@20'],
            candidate['hit@20'],
        ])
        official_average = row['official_surface']['average']
        official_rows.append([
            run_name,
            official_average.get('ndcg@10'),
            official_average.get('mrr@20'),
            official_average.get('map@100'),
            official_average.get('recall@100'),
        ])
        train_average = row['train_surface']['average']
        train_rows.append([
            run_name,
            train_average.get('ndcg@10'),
            train_average.get('mrr@20'),
            train_average.get('map@100'),
            train_average.get('recall@100'),
            row['train_surface']['complete'],
        ])

    lines.extend(['## Candidate Proxy', ''])
    lines.extend(render_table(
        ['run', 'step', 'selection', 'mrr@20', 'hit@20'],
        candidate_rows,
    ))
    lines.extend(['', '## Official Surface Average', ''])
    lines.extend(render_table(
        ['run', 'ndcg@10', 'mrr@20', 'map@100', 'recall@100'],
        official_rows,
    ))
    lines.extend(['', '## Train-Split Surface Average', ''])
    lines.extend(render_table(
        ['run', 'ndcg@10', 'mrr@20', 'map@100', 'recall@100', 'complete'],
        train_rows,
    ))

    lines.extend(['', '## Pairwise Alignment', ''])
    for name, payload in summary['pairwise_alignment'].items():
        lines.append(f'### {name}')
        lines.append('')
        lines.append('```json')
        lines.append(json.dumps(payload, indent=2, sort_keys=True))
        lines.append('```')
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


def main() -> int:
    args = parse_args()
    summary = build_summary(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_markdown(summary), encoding='utf-8')
    print(f'wrote {args.output_json}')
    print(f'wrote {args.output_md}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
