#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


METRICS = ('recall_at_100', 'mrr_at_20', 'ndcg_at_10', 'map_at_100')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Summarize M1100 semantic-neighbor posting result against the '
            'M1050 low-fanout atom-posting baseline.'
        ),
    )
    parser.add_argument(
        '--baseline-json',
        type=Path,
        default=Path(
            '/Volumes/Betty/Tmp/ii42-m1000/official-unified-v1/'
            'm1050_broad_atom_posting_terms.json',
        ),
    )
    parser.add_argument(
        '--result-json',
        type=Path,
        default=Path('m1100_semantic_neighbor_posting_s1050.json'),
    )
    parser.add_argument(
        '--result-partial-glob',
        default='m1100_semantic_neighbor_posting_s1050_*.partial.json',
        help=(
            'Partial result glob used when --result-json is not available. '
            'The glob is resolved relative to the result JSON directory.'
        ),
    )
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path('ii42-m1100-semantic-neighbor-posting-result.json'),
    )
    parser.add_argument(
        '--output-md',
        type=Path,
        default=Path('docs/research-reports/m1100-m1199/ii42-m1100-semantic-neighbor-posting-result-report.md'),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def read_result(args: argparse.Namespace) -> dict[str, Any]:
    if args.result_json.exists():
        return read_json(args.result_json)

    partials = sorted(
        args.result_json.parent.glob(args.result_partial_glob),
    )
    if not partials:
        raise FileNotFoundError(
            f'no final result or partials found for {args.result_json}',
        )

    dataset_results: dict[str, Any] = {}
    config: dict[str, Any] = {}
    train_history: dict[str, Any] = {}
    for partial in partials:
        payload = read_json(partial)
        dataset = str(payload['dataset'])
        dataset_results[dataset] = payload['result']
        config = payload.get('config', config)
        train_history = payload.get('train_history', train_history)
    return {
        'config': config,
        'datasets': sorted(dataset_results),
        'dataset_results': dataset_results,
        'aggregate_rows': aggregate_rows(dataset_results),
        'partial_result': True,
        'partial_files': [str(path) for path in partials],
        'train_history': train_history,
    }


def aggregate_rows(dataset_results: Mapping[str, Any]) -> dict[str, Any]:
    row_names = sorted({
        row_name
        for result in dataset_results.values()
        for row_name in result['rows']
    })
    aggregate: dict[str, Any] = {}
    for row_name in row_names:
        aggregate[row_name] = {}
        for split in ('all', 'train', 'heldout'):
            total = 0.0
            weighted: dict[str, float] = {metric: 0.0 for metric in METRICS}
            for result in dataset_results.values():
                if row_name not in result['rows']:
                    continue
                query_count = float(result.get('queries', 0.0))
                total += query_count
                for metric in METRICS:
                    weighted[metric] += (
                        query_count
                        * float(result['rows'][row_name][split][metric])
                    )
            aggregate[row_name][split] = {
                metric: weighted[metric] / max(1.0, total)
                for metric in METRICS
            }
    return aggregate


def restrict_payload_datasets(
    payload: Mapping[str, Any],
    datasets: set[str],
) -> dict[str, Any]:
    dataset_results = {
        dataset: result
        for dataset, result in payload.get('dataset_results', {}).items()
        if dataset in datasets
    }
    restricted = dict(payload)
    restricted['datasets'] = sorted(dataset_results)
    restricted['dataset_results'] = dataset_results
    restricted['aggregate_rows'] = aggregate_rows(dataset_results)
    return restricted


def fmt(value: float) -> str:
    return f'{value:.6f}'


def row_metrics(rows: Mapping[str, Any], row_name: str) -> dict[str, float]:
    heldout = rows[row_name]['heldout']
    return {metric: float(heldout[metric]) for metric in METRICS}


def subtract(
    left: Mapping[str, float],
    right: Mapping[str, float],
) -> dict[str, float]:
    return {
        metric: float(left[metric]) - float(right[metric])
        for metric in METRICS
    }


def aggregate_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    rows = payload['aggregate_rows']
    return {
        'lexical_bm25': row_metrics(rows, 'lexical_bm25'),
        'atom_only': row_metrics(rows, 'posting_utility_atom_bm25'),
        'unified_scale_0.5': row_metrics(rows, 'unified_scale_0.5'),
        'unified_0.5_minus_lexical': subtract(
            row_metrics(rows, 'unified_scale_0.5'),
            row_metrics(rows, 'lexical_bm25'),
        ),
        'atom_only_minus_lexical': subtract(
            row_metrics(rows, 'posting_utility_atom_bm25'),
            row_metrics(rows, 'lexical_bm25'),
        ),
    }


def dataset_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for dataset, result in payload.get('dataset_results', {}).items():
        rows = result['rows']
        summary[dataset] = {
            'lexical_bm25': row_metrics(rows, 'lexical_bm25'),
            'atom_only': row_metrics(rows, 'posting_utility_atom_bm25'),
            'unified_scale_0.5': row_metrics(rows, 'unified_scale_0.5'),
            'unified_0.5_minus_lexical': subtract(
                row_metrics(rows, 'unified_scale_0.5'),
                row_metrics(rows, 'lexical_bm25'),
            ),
            'atom_only_minus_lexical': subtract(
                row_metrics(rows, 'posting_utility_atom_bm25'),
                row_metrics(rows, 'lexical_bm25'),
            ),
            'atom_df': result.get('atom_df', {}),
        }
    return summary


def pass_gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    m1100 = summary['m1100']['aggregate']
    m1050 = summary['m1050']['aggregate']
    unified_delta = m1100['unified_0.5_minus_lexical']
    m1100_vs_m1050 = summary['m1100_minus_m1050']['unified_scale_0.5']
    return {
        'beats_lexical_recall': unified_delta['recall_at_100'] > 0.0,
        'beats_lexical_map': unified_delta['map_at_100'] > 0.0,
        'no_mrr_regression_vs_lexical': unified_delta['mrr_at_20'] >= 0.0,
        'no_ndcg_regression_vs_lexical': unified_delta['ndcg_at_10'] >= 0.0,
        'beats_m1050_metric_count': sum(
            1 for metric in METRICS
            if m1100_vs_m1050[metric] >= 0.0
        ),
        'atom_only_improves_metric_count': sum(
            1 for metric in METRICS
            if (
                m1100['atom_only'][metric]
                >= m1050['atom_only'][metric]
            )
        ),
    }


def metric_table(rows: Mapping[str, Mapping[str, float]]) -> str:
    lines = [
        '| Row | Recall@100 | MRR@20 | NDCG@10 | MAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for row_name, row in rows.items():
        lines.append(
            '| '
            + row_name
            + ' | '
            + ' | '.join(fmt(row[metric]) for metric in METRICS)
            + ' |'
        )
    return '\n'.join(lines)


def write_markdown(summary: Mapping[str, Any], path: Path) -> None:
    gate = summary['gate']
    verdict = (
        'pass'
        if (
            gate['beats_lexical_recall']
            and gate['beats_lexical_map']
            and gate['no_mrr_regression_vs_lexical']
            and gate['no_ndcg_regression_vs_lexical']
            and gate['beats_m1050_metric_count'] >= 2
        )
        else 'fail'
    )
    lines = [
        '# ii42 M1100 Semantic-Neighbor Posting Result',
        '',
        f'Verdict: `{verdict}`',
        '',
        f"Result scope: `{summary['result_scope']}`",
        '',
        '## M1100 Heldout Aggregate',
        '',
        metric_table(summary['m1100']['aggregate']),
        '',
        '## M1050 Heldout Aggregate',
        '',
        metric_table(summary['m1050']['aggregate']),
        '',
        '## M1100 Minus M1050',
        '',
        metric_table(summary['m1100_minus_m1050']),
        '',
        '## Gate',
        '',
        '| Check | Value |',
        '| --- | ---: |',
    ]
    for key, value in gate.items():
        lines.append(f'| `{key}` | `{value}` |')
    lines.extend([
        '',
        '## Per-Dataset M1100 Unified 0.5 Deltas Versus Lexical',
        '',
        '| Dataset | dRecall@100 | dMRR@20 | dNDCG@10 | dMAP@100 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ])
    for dataset, row in summary['m1100']['datasets'].items():
        delta = row['unified_0.5_minus_lexical']
        lines.append(
            '| '
            + dataset
            + ' | '
            + ' | '.join(fmt(delta[metric]) for metric in METRICS)
            + ' |'
        )
    lines.append('')
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    args = parse_args()
    baseline = read_json(args.baseline_json)
    result = read_result(args)
    if result.get('partial_result'):
        baseline = restrict_payload_datasets(
            baseline,
            set(result.get('dataset_results', {})),
        )
    summary = {
        'schema': 'm1100_semantic_neighbor_result_v1',
        'result_scope': 'partial' if result.get('partial_result') else 'final',
        'm1050': {
            'path': str(args.baseline_json),
            'aggregate': aggregate_summary(baseline),
            'datasets': dataset_summary(baseline),
        },
        'm1100': {
            'path': str(args.result_json),
            'aggregate': aggregate_summary(result),
            'datasets': dataset_summary(result),
            'semantic_pair_counts': result.get('semantic_pair_counts', {}),
            'partial_files': result.get('partial_files', []),
        },
    }
    summary['m1100_minus_m1050'] = {
        row_name: subtract(
            summary['m1100']['aggregate'][row_name],
            summary['m1050']['aggregate'][row_name],
        )
        for row_name in ('lexical_bm25', 'atom_only', 'unified_scale_0.5')
    }
    summary['gate'] = pass_gate(summary)
    args.output_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    write_markdown(summary, args.output_md)


if __name__ == '__main__':
    main()
