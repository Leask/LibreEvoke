#!/usr/bin/env python3
"""Summarize fixed-policy M1972 native compact-dense rows."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Summarize M1972 native rows.')
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default=(
            'arguana,fiqa,nfcorpus,scidocs,scifact,'
            'trec-covid,webis-touche2020'
        ),
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--title', default='M1972 Native Compact Dense Matrix')
    return parser.parse_args()


def summarize(
    run_root: Path,
    datasets: tuple[str, ...],
    *,
    title: str,
) -> dict[str, Any]:
    rows = []
    policies: list[dict[str, Any]] = []
    for dataset in datasets:
        path = run_root / 'results' / dataset / 'summary.json'
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('dataset') != dataset:
            raise ValueError(f'{path}: dataset mismatch')
        policies.append(payload['policy'])
        rows.append({
            'dataset': dataset,
            'decision': payload['decision'],
            'queries': payload['queries'],
            'baseline': payload['summary']['baseline'],
            'corrected': payload['summary']['corrected'],
            'delta_vs_baseline': payload['summary']['delta_vs_baseline'],
            'mean_candidates': payload['summary']['mean_candidates'],
            'latency_ms': payload['summary']['latency_ms'],
        })
    macro = {
        variant: {
            metric: statistics.fmean(
                float(row[variant][metric]) for row in rows
            )
            for metric in METRICS
        }
        for variant in ('baseline', 'corrected')
    }
    macro['delta_vs_baseline'] = {
        metric: macro['corrected'][metric] - macro['baseline'][metric]
        for metric in METRICS
    }
    passed = all(row['decision'] == 'native_canary_pass' for row in rows)
    if any(policy != policies[0] for policy in policies[1:]):
        raise ValueError('native rows use inconsistent policies')
    return {
        'schema': 'm1972_native_compact_dense_matrix_v1',
        'title': title,
        'policy': policies[0],
        'decision': 'native_matrix_pass' if passed else 'native_matrix_reject',
        'datasets': rows,
        'macro': macro,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# {payload['title']}",
        '',
        f"Decision: **{payload['decision']}**.",
        '',
        '| Dataset | Variant | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | p95 ms |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['datasets']:
        for variant in ('baseline', 'corrected'):
            metrics = row[variant]
            latency = (
                row['latency_ms']['candidate']['p95']
                if variant == 'baseline'
                else row['latency_ms']['total']['p95']
            )
            lines.append(
                f"| {row['dataset']} | {variant} | "
                f"{metrics['ndcg_at_10']:.6f} | "
                f"{metrics['map_at_100']:.6f} | "
                f"{metrics['recall_at_100']:.6f} | "
                f"{metrics['mrr_at_20']:.6f} | "
                f"{metrics['candidate_upper_bound']:.6f} | {latency:.3f} |"
            )
    lines.extend(['', '## Macro', ''])
    for variant in ('baseline', 'corrected', 'delta_vs_baseline'):
        row = payload['macro'][variant]
        lines.append(
            f"- `{variant}`: NDCG `{row['ndcg_at_10']:.6f}`, "
            f"MAP `{row['map_at_100']:.6f}`, "
            f"Recall `{row['recall_at_100']:.6f}`, "
            f"MRR `{row['mrr_at_20']:.6f}`, "
            f"CUB `{row['candidate_upper_bound']:.6f}`."
        )
    return '\n'.join(lines) + '\n'


def main() -> None:
    args = parse_args()
    datasets = tuple(
        value.strip() for value in args.datasets.split(',') if value.strip()
    )
    payload = summarize(args.run_root, datasets, title=args.title)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps(payload['macro'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
