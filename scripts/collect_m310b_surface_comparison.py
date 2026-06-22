#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRICS = ('recall@100', 'mrr@20', 'ndcg@10', 'map@100')
DEFAULT_SURFACES = (
    'bm25',
    'sae',
    'latent_binary_bm25',
    'bm25_plus_latent_binary_bm25_additive_w0p35',
    'bm25_plus_latent_binary_bm25_additive_w0p5',
    'bm25_plus_latent_binary_bm25_zscore_w0p35',
    'bm25_plus_latent_binary_bm25_zscore_w0p4',
    'bm25_plus_latent_binary_bm25_zscore_w0p45',
    'bm25_plus_latent_binary_bm25_zscore_w0p5',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Collect base-vs-diff M310B hard-surface eval tables.',
    )
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    parser.add_argument('--base-variant', default='base_m190')
    parser.add_argument('--diff-variant', default='diff_query')
    parser.add_argument(
        '--datasets',
        default='',
        help='Optional comma-separated dataset order. Defaults to discovered.',
    )
    parser.add_argument(
        '--surfaces',
        default=','.join(DEFAULT_SURFACES),
        help='Comma-separated metric rows to include.',
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def query_count(run_root: Path, variant: str, dataset: str) -> int:
    summary = read_json(
        run_root / variant / dataset / 'posting_surface_summary.json',
    )
    return int(summary['query_count'])


def weighted_metrics(rows: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    total = sum(weight for weight, _metrics in rows)
    if total <= 0:
        raise ValueError('no query weight')
    return {
        metric: sum(weight * float(values[metric]) for weight, values in rows) / total
        for metric in METRICS
    }


def metric_row(
    *,
    run_root: Path,
    variant: str,
    dataset: str,
    surface: str,
) -> dict[str, float]:
    payload = read_json(run_root / variant / dataset / 'm310_eval.json')
    metrics = payload['metrics']
    if surface not in metrics:
        raise KeyError(f'{variant}/{dataset}: no surface {surface}')
    return {metric: float(metrics[surface][metric]) for metric in METRICS}


def format_float(value: float) -> str:
    return f'{value:.6f}'


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' for _header in headers) + ' |',
    ]
    for row in rows:
        lines.append('| ' + ' | '.join(row) + ' |')
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    surfaces = [item.strip() for item in args.surfaces.split(',') if item.strip()]
    if args.datasets:
        datasets = [item.strip() for item in args.datasets.split(',') if item.strip()]
    else:
        datasets = sorted(
            path.name
            for path in (args.run_root / args.base_variant).iterdir()
            if path.is_dir() and (path / 'm310_eval.json').is_file()
        )

    by_variant: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    aggregate: dict[str, dict[str, dict[str, float]]] = {}
    query_counts: dict[str, int] = {}
    for dataset in datasets:
        query_counts[dataset] = query_count(args.run_root, args.base_variant, dataset)

    for variant in (args.base_variant, args.diff_variant):
        by_variant[variant] = {}
        aggregate[variant] = {}
        for dataset in datasets:
            by_variant[variant][dataset] = {}
            for surface in surfaces:
                by_variant[variant][dataset][surface] = metric_row(
                    run_root=args.run_root,
                    variant=variant,
                    dataset=dataset,
                    surface=surface,
                )
        for surface in surfaces:
            aggregate[variant][surface] = weighted_metrics(
                [
                    (query_counts[dataset], by_variant[variant][dataset][surface])
                    for dataset in datasets
                ],
            )

    deltas: dict[str, dict[str, float]] = {}
    for surface in surfaces:
        deltas[surface] = {
            metric: (
                aggregate[args.diff_variant][surface][metric]
                - aggregate[args.base_variant][surface][metric]
            )
            for metric in METRICS
        }

    output = {
        'aggregate': aggregate,
        'base_variant': args.base_variant,
        'datasets': datasets,
        'diff_variant': args.diff_variant,
        'deltas': deltas,
        'per_dataset': by_variant,
        'query_counts': query_counts,
        'surfaces': surfaces,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )

    md: list[str] = []
    md.append('# M310B Official Subset Surface Comparison')
    md.append('')
    md.append(
        'Query-count weighted base-vs-diff comparison over local official '
        'M310B hard posting surfaces.',
    )
    md.append('')
    md.append('## Query Counts')
    md.append('')
    md.append(
        markdown_table(
            ['dataset', 'queries'],
            [[dataset, str(query_counts[dataset])] for dataset in datasets],
        ),
    )
    md.append('')
    md.append('## Aggregate')
    md.append('')
    aggregate_rows: list[list[str]] = []
    for variant in (args.base_variant, args.diff_variant):
        for surface in surfaces:
            row = [variant, surface]
            row.extend(format_float(aggregate[variant][surface][metric]) for metric in METRICS)
            aggregate_rows.append(row)
    md.append(markdown_table(['variant', 'surface', *METRICS], aggregate_rows))
    md.append('')
    md.append('## Diff Minus Base')
    md.append('')
    delta_rows: list[list[str]] = []
    for surface in surfaces:
        row = [surface]
        row.extend(
            ('+' if deltas[surface][metric] >= 0.0 else '')
            + format_float(deltas[surface][metric])
            for metric in METRICS
        )
        delta_rows.append(row)
    md.append(markdown_table(['surface', *METRICS], delta_rows))
    md.append('')
    for surface in surfaces:
        if surface not in ('sae', 'bm25_plus_latent_binary_bm25_zscore_w0p5'):
            continue
        md.append(f'## Per-Dataset {surface}')
        md.append('')
        rows: list[list[str]] = []
        for dataset in datasets:
            base = by_variant[args.base_variant][dataset][surface]
            diff = by_variant[args.diff_variant][dataset][surface]
            rows.append(
                [
                    dataset,
                    format_float(base['mrr@20']),
                    format_float(diff['mrr@20']),
                    ('+' if diff['mrr@20'] - base['mrr@20'] >= 0.0 else '')
                    + format_float(diff['mrr@20'] - base['mrr@20']),
                    format_float(base['ndcg@10']),
                    format_float(diff['ndcg@10']),
                    ('+' if diff['ndcg@10'] - base['ndcg@10'] >= 0.0 else '')
                    + format_float(diff['ndcg@10'] - base['ndcg@10']),
                ],
            )
        md.append(
            markdown_table(
                [
                    'dataset',
                    'base mrr@20',
                    'diff mrr@20',
                    'delta mrr@20',
                    'base ndcg@10',
                    'diff ndcg@10',
                    'delta ndcg@10',
                ],
                rows,
            ),
        )
        md.append('')

    args.output_md.write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(args.output_md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
