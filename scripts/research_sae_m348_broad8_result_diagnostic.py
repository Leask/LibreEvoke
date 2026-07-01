#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


METRICS = (
    'recall_at_100',
    'mrr_at_20',
    'ndcg_at_10',
    'map_at_100',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'M348: compare broad8 result JSONs and expose residual scorer '
            'gap, per-dataset regressions, and query-diagnostic categories.'
        ),
    )
    parser.add_argument(
        '--run',
        action='append',
        required=True,
        help='Named result JSON as NAME=PATH. Repeat for each run.',
    )
    parser.add_argument('--target-run', default='m346')
    parser.add_argument('--baseline-run', default='m344')
    parser.add_argument('--variant', default='df_le_0p25')
    parser.add_argument('--split', default='heldout')
    parser.add_argument(
        '--scorer-row',
        default='df_le_0p25_m322_scorer',
    )
    parser.add_argument(
        '--upper-row',
        default='df_le_0p25_candidate_upper_bound',
    )
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path)
    return parser.parse_args()


def load_runs(entries: list[str]) -> dict[str, dict[str, Any]]:
    runs: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if '=' not in entry:
            raise ValueError(f'--run must be NAME=PATH, got {entry!r}')
        name, raw_path = entry.split('=', 1)
        path = Path(raw_path)
        if not name:
            raise ValueError(f'empty run name in {entry!r}')
        with path.open('r', encoding='utf-8') as handle:
            runs[name] = json.load(handle)
    return runs


def metric_row(row: Mapping[str, Any]) -> dict[str, float]:
    return {
        metric: float(row.get(metric, 0.0))
        for metric in METRICS
    }


def row_metrics(
    payload: Mapping[str, Any],
    *,
    variant: str,
    row_name: str,
    split: str,
) -> dict[str, float]:
    return metric_row(
        payload['aggregate_rows'][variant][row_name][split],
    )


def dataset_row_metrics(
    dataset_payload: Mapping[str, Any],
    *,
    row_name: str,
    split: str,
) -> dict[str, float]:
    return metric_row(dataset_payload['rows'][row_name][split])


def subtract(
    left: Mapping[str, float],
    right: Mapping[str, float],
) -> dict[str, float]:
    return {
        metric: float(left.get(metric, 0.0)) - float(right.get(metric, 0.0))
        for metric in METRICS
    }


def diagnostic_counts(dataset_payload: Mapping[str, Any]) -> dict[str, int]:
    categories = (
        dataset_payload.get('query_diagnostics', {})
        .get('categories', {})
    )
    return {
        str(name): int(payload.get('count', 0))
        for name, payload in categories.items()
    }


def diagnostic_summary(dataset_payload: Mapping[str, Any]) -> dict[str, Any]:
    summary = (
        dataset_payload.get('query_diagnostics', {})
        .get('summary', {})
    )
    queries = int(summary.get('queries', 0))
    top10 = int(summary.get('queries_with_relevant_in_top10', 0))
    top20 = int(summary.get('queries_with_relevant_in_top20', 0))
    return {
        'queries': queries,
        'top10_queries': top10,
        'top20_queries': top20,
        'top10_rate': top10 / max(1, queries),
        'top20_rate': top20 / max(1, queries),
        'avg_best_relevant_rank': float(
            summary.get('avg_best_relevant_rank', 0.0),
        ),
    }


def classify_dataset(
    *,
    scorer: Mapping[str, float],
    upper: Mapping[str, float],
    delta_vs_baseline: Mapping[str, float],
    diagnostics: Mapping[str, Any],
) -> list[str]:
    tags: list[str] = []
    if upper['recall_at_100'] < 0.70:
        tags.append('candidate_ceiling')
    if upper['recall_at_100'] - scorer['recall_at_100'] > 0.20:
        tags.append('top100_recall_gap')
    if upper['ndcg_at_10'] - scorer['ndcg_at_10'] > 0.40:
        tags.append('top_rank_gap')
    if diagnostics['summary']['top20_rate'] < 0.75:
        tags.append('many_queries_ranked_low')
    if delta_vs_baseline['ndcg_at_10'] < -0.005:
        tags.append('regressed_vs_baseline')
    return tags


def build_diagnostic(
    runs: Mapping[str, Mapping[str, Any]],
    *,
    target_run: str,
    baseline_run: str,
    variant: str,
    split: str,
    scorer_row: str,
    upper_row: str,
) -> dict[str, Any]:
    target = runs[target_run]
    baseline = runs[baseline_run]
    aggregate: dict[str, Any] = {}
    for name, payload in runs.items():
        scorer = row_metrics(
            payload,
            variant=variant,
            row_name=scorer_row,
            split=split,
        )
        upper = row_metrics(
            payload,
            variant=variant,
            row_name=upper_row,
            split=split,
        )
        aggregate[name] = {
            'scorer': scorer,
            'candidate_upper_bound': upper,
            'upper_gap': subtract(upper, scorer),
        }

    target_datasets = (
        target['variants'][variant]['dataset_results']
    )
    baseline_datasets = (
        baseline['variants'][variant]['dataset_results']
    )
    datasets: dict[str, Any] = {}
    category_totals: dict[str, int] = {}
    for dataset, dataset_payload in sorted(target_datasets.items()):
        scorer = dataset_row_metrics(
            dataset_payload,
            row_name=scorer_row,
            split=split,
        )
        upper = dataset_row_metrics(
            dataset_payload,
            row_name=upper_row,
            split=split,
        )
        baseline_scorer = dataset_row_metrics(
            baseline_datasets[dataset],
            row_name=scorer_row,
            split=split,
        )
        counts = diagnostic_counts(dataset_payload)
        for name, count in counts.items():
            category_totals[name] = category_totals.get(name, 0) + count
        diagnostics = {
            'summary': diagnostic_summary(dataset_payload),
            'categories': counts,
        }
        delta_vs_baseline = subtract(scorer, baseline_scorer)
        datasets[dataset] = {
            'scorer': scorer,
            'candidate_upper_bound': upper,
            'upper_gap': subtract(upper, scorer),
            'delta_vs_baseline': delta_vs_baseline,
            'diagnostics': diagnostics,
            'tags': classify_dataset(
                scorer=scorer,
                upper=upper,
                delta_vs_baseline=delta_vs_baseline,
                diagnostics=diagnostics,
            ),
        }

    return {
        'config': {
            'target_run': target_run,
            'baseline_run': baseline_run,
            'variant': variant,
            'split': split,
            'scorer_row': scorer_row,
            'upper_row': upper_row,
        },
        'aggregate': aggregate,
        'aggregate_delta_vs_baseline': subtract(
            aggregate[target_run]['scorer'],
            aggregate[baseline_run]['scorer'],
        ),
        'datasets': datasets,
        'category_totals': category_totals,
        'rankings': {
            'largest_ndcg_upper_gap': sorted(
                datasets,
                key=lambda name: datasets[name]['upper_gap']['ndcg_at_10'],
                reverse=True,
            ),
            'largest_map_upper_gap': sorted(
                datasets,
                key=lambda name: datasets[name]['upper_gap']['map_at_100'],
                reverse=True,
            ),
            'largest_ndcg_regression': sorted(
                datasets,
                key=lambda name: datasets[name][
                    'delta_vs_baseline'
                ]['ndcg_at_10'],
            ),
            'largest_map_gain': sorted(
                datasets,
                key=lambda name: datasets[name][
                    'delta_vs_baseline'
                ]['map_at_100'],
                reverse=True,
            ),
        },
    }


def format_metric(value: float) -> str:
    return f'{value:.6f}'


def markdown_table(rows: list[list[str]]) -> str:
    widths = [
        max(len(row[index]) for row in rows)
        for index in range(len(rows[0]))
    ]
    lines: list[str] = []
    for row_index, row in enumerate(rows):
        line = '| ' + ' | '.join(
            value.rjust(widths[index])
            for index, value in enumerate(row)
        ) + ' |'
        lines.append(line)
        if row_index == 0:
            lines.append('| ' + ' | '.join('-' * width for width in widths) + ' |')
    return '\n'.join(lines)


def write_markdown(path: Path, diagnostic: Mapping[str, Any]) -> None:
    aggregate_rows = [[
        'Run',
        'R@100',
        'MRR@20',
        'NDCG@10',
        'MAP@100',
        'UB NDCG Gap',
        'UB MAP Gap',
    ]]
    for run_name, payload in diagnostic['aggregate'].items():
        scorer = payload['scorer']
        gap = payload['upper_gap']
        aggregate_rows.append([
            run_name,
            format_metric(scorer['recall_at_100']),
            format_metric(scorer['mrr_at_20']),
            format_metric(scorer['ndcg_at_10']),
            format_metric(scorer['map_at_100']),
            format_metric(gap['ndcg_at_10']),
            format_metric(gap['map_at_100']),
        ])

    dataset_rows = [[
        'Dataset',
        'dNDCG',
        'dMAP',
        'NDCG Gap',
        'MAP Gap',
        'Top20 Rate',
        'Tags',
    ]]
    datasets = diagnostic['datasets']
    for dataset in diagnostic['rankings']['largest_ndcg_upper_gap']:
        payload = datasets[dataset]
        delta = payload['delta_vs_baseline']
        gap = payload['upper_gap']
        top20 = payload['diagnostics']['summary']['top20_rate']
        dataset_rows.append([
            dataset,
            format_metric(delta['ndcg_at_10']),
            format_metric(delta['map_at_100']),
            format_metric(gap['ndcg_at_10']),
            format_metric(gap['map_at_100']),
            f'{top20:.3f}',
            ', '.join(payload['tags']),
        ])

    lines = [
        '# ii42 M348 Broad8 Result Diagnostic',
        '',
        '## Summary',
        '',
        (
            'M348 is a no-GPU diagnostic over completed broad8 result JSONs. '
            'It compares scorer quality against candidate upper bound and '
            'checks whether M346A gains come from true residual recovery or '
            'from small top-rank reshuffling.'
        ),
        '',
        '## Aggregate',
        '',
        markdown_table(aggregate_rows),
        '',
        '## Dataset Gap Ranking',
        '',
        markdown_table(dataset_rows),
        '',
        '## Diagnostic Category Totals',
        '',
    ]
    for name, count in sorted(diagnostic['category_totals'].items()):
        lines.append(f'- `{name}`: {count}')
    lines.extend([
        '',
        '## Interpretation',
        '',
        (
            'M346A remains the best completed broad8 variant, but the gap to '
            'candidate upper bound is still dominated by ranking quality. The '
            'main residual is not another binary admission loss; it is that '
            'many qrel positives already in the pool are not promoted high '
            'enough, especially on datasets with large top-rank gaps.'
        ),
        '',
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    args = parse_args()
    runs = load_runs(args.run)
    diagnostic = build_diagnostic(
        runs,
        target_run=args.target_run,
        baseline_run=args.baseline_run,
        variant=args.variant,
        split=args.split,
        scorer_row=args.scorer_row,
        upper_row=args.upper_row,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(diagnostic, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    if args.output_md is not None:
        write_markdown(args.output_md, diagnostic)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
