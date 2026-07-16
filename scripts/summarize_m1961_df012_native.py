#!/usr/bin/env python3
"""Summarize fixed-DF M1961 native replay against frozen raw M190."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


DATASETS = (
    'nfcorpus',
    'scifact',
    'arguana',
    'fiqa',
    'scidocs',
    'trec-covid',
    'webis-touche2020',
    'quora',
    'cqadupstack',
)
PRINCIPAL_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
)
ALL_METRICS = (
    'candidate_upper_bound',
    *PRINCIPAL_METRICS,
    'dense_overlap_at_100',
)
EXPECTED_THRESHOLD = 0.12
MACRO_LOSS_FLOOR = -0.002
ROW_LOSS_FLOOR = -0.01
COST_REDUCTION_FLOOR = 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--run-root',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1'
        ),
    )
    parser.add_argument(
        '--baseline-matrix',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1/'
            'm1960_broad9_matrix.json'
        ),
    )
    parser.add_argument('--datasets', default=','.join(DATASETS))
    parser.add_argument('--surface-name', default='broad9')
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1/'
            'm1961_broad9_df012_matrix.json'
        ),
    )
    parser.add_argument(
        '--output-report',
        type=Path,
        default=Path(
            'docs/research-reports/m1900-m1999/'
            'ii42-m1961-m190-query-df-pruning-native-report.md'
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'expected JSON object: {path}')
    return value


def native_summary(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get('summary', payload)
    if not isinstance(summary, dict):
        raise ValueError('native summary is not an object')
    return summary


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def metric_delta(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, float]:
    return {
        metric: float(candidate[metric]) - float(baseline[metric])
        for metric in ALL_METRICS
    }


def equal_metrics(
    left: dict[str, Any],
    right: dict[str, Any],
) -> bool:
    return all(
        abs(float(left[metric]) - float(right[metric])) <= 1.0e-12
        for metric in ALL_METRICS
    )


def evaluate_gates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError('cannot evaluate an empty replay')
    macro_deltas = {
        metric: mean(row['delta'][metric] for row in rows)
        for metric in ALL_METRICS
    }
    mean_touch_reduction = mean(
        row['cost']['touch_reduction']['mean'] for row in rows
    )
    p95_touch_reduction = mean(
        row['cost']['touch_reduction']['p95'] for row in rows
    )
    query_weighted_touch_reduction = 1.0 - (
        sum(row['cost']['retained_touches'] for row in rows)
        / max(sum(row['cost']['source_touches'] for row in rows), 1)
    )
    macro_quality_floor_pass = all(
        macro_deltas[metric] >= MACRO_LOSS_FLOOR
        for metric in PRINCIPAL_METRICS
    )
    principal_improvement = any(
        macro_deltas[metric] > 0.0
        for metric in PRINCIPAL_METRICS
    )
    row_quality_floor_pass = all(
        row['delta'][metric] >= ROW_LOSS_FLOOR
        for row in rows
        for metric in PRINCIPAL_METRICS
    )
    identity_pass = all(row['identity_pass'] for row in rows)
    no_empty_queries = all(
        row['cost']['zero_query_count'] == 0 for row in rows
    )
    cost_pass = (
        mean_touch_reduction >= COST_REDUCTION_FLOOR
        and p95_touch_reduction >= COST_REDUCTION_FLOOR
    )
    quality_pass = (
        macro_quality_floor_pass
        and principal_improvement
        and row_quality_floor_pass
    )
    overall_pass = (
        cost_pass
        and quality_pass
        and identity_pass
        and no_empty_queries
    )
    return {
        'cost_pass': cost_pass,
        'identity_pass': identity_pass,
        'macro_deltas': macro_deltas,
        'macro_mean_touch_reduction': mean_touch_reduction,
        'macro_p95_touch_reduction': p95_touch_reduction,
        'macro_quality_floor_pass': macro_quality_floor_pass,
        'no_empty_queries': no_empty_queries,
        'overall_pass': overall_pass,
        'principal_improvement': principal_improvement,
        'quality_pass': quality_pass,
        'query_weighted_mean_touch_reduction': (
            query_weighted_touch_reduction
        ),
        'row_quality_floor_pass': row_quality_floor_pass,
    }


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    datasets = tuple(
        value.strip()
        for value in args.datasets.split(',')
        if value.strip()
    )
    if not datasets or len(datasets) != len(set(datasets)):
        raise ValueError('--datasets must contain unique dataset names')
    baseline_matrix = load_json(args.baseline_matrix)
    baseline_rows = {
        str(row['dataset']): row
        for row in baseline_matrix['rows']
    }
    rows: list[dict[str, Any]] = []
    checkpoint_hashes: set[str] = set()
    for dataset in datasets:
        matrix_row = baseline_rows[dataset]
        result_root = args.run_root / 'results' / dataset
        baseline_payload = load_json(
            result_root / 'raw' / 'summary.json'
        )
        candidate_payload = load_json(
            result_root / 'raw_df012' / 'summary.json'
        )
        baseline = native_summary(baseline_payload)
        candidate = native_summary(candidate_payload)
        if not equal_metrics(baseline, matrix_row['methods']['m190_raw']):
            raise ValueError(f'{dataset}: M1960 matrix/raw result differs')
        manifest = load_json(
            args.run_root
            / 'derived'
            / 'm1961'
            / f'{dataset}.sae_df012.manifest.json'
        )
        config = manifest['config']
        if config != {
            'dataset': dataset,
            'maximum_df': int(
                EXPECTED_THRESHOLD
                * int(manifest['stats']['document_count'])
            ),
            'maximum_df_ratio': EXPECTED_THRESHOLD,
            'qrels_used': False,
        }:
            raise ValueError(f'{dataset}: derived policy differs')
        checkpoint_hashes.add(str(manifest['lineage']['checkpoint_sha256']))
        same_tables = all(
            baseline_payload.get(key) == candidate_payload.get(key)
            for key in (
                'atom_postings_table',
                'base_schema',
                'doc_atom_table',
            )
        )
        same_query_identity = (
            str(baseline['query_ids_sha256'])
            == str(candidate['query_ids_sha256'])
            and int(baseline['query_count'])
            == int(candidate['query_count'])
        )
        stats = manifest['stats']
        rows.append({
            'baseline': baseline,
            'candidate': candidate,
            'cost': {
                'retained_nnz_ratio': float(stats['retained_nnz_ratio']),
                'retained_touch_stats': stats['retained_touch_stats'],
                'retained_touches': int(stats['retained_touches']),
                'source_touch_stats': stats['source_touch_stats'],
                'source_touches': int(stats['source_touches']),
                'touch_reduction': stats['touch_reduction'],
                'zero_query_count': int(stats['zero_query_count']),
            },
            'dataset': dataset,
            'delta': metric_delta(candidate, baseline),
            'identity_pass': same_tables and same_query_identity,
            'query_count': int(candidate['query_count']),
            'query_ids_sha256': str(candidate['query_ids_sha256']),
        })
    if len(checkpoint_hashes) != 1:
        raise ValueError('derived surfaces do not share one checkpoint')
    macro = {
        name: {
            metric: mean(row[name][metric] for row in rows)
            for metric in ALL_METRICS
        }
        for name in ('baseline', 'candidate')
    }
    return {
        'contract': {
            'checkpoint_sha256': checkpoint_hashes.pop(),
            'cost_macro': 'equal-dataset mean of per-row reductions',
            'datasets': list(datasets),
            'maximum_df_ratio': EXPECTED_THRESHOLD,
            'qrels_used_for_modern_selection': False,
            'selection': 'global fixed; no dataset-specific tuning',
            'surface_name': args.surface_name,
            'threshold_origin': (
                'historical M150 C4 label-informed balanced point'
            ),
        },
        'dataset_count': len(rows),
        'gates': evaluate_gates(rows),
        'macro': macro,
        'rows': rows,
        'schema': 'm1961_m190_df012_native_matrix_v1',
    }


def format_metric(value: float) -> str:
    return f'{value:.6f}'


def render_report(payload: dict[str, Any]) -> str:
    gates = payload['gates']
    macro = payload['macro']
    decision = 'PASS' if gates['overall_pass'] else 'FAIL'
    lines = [
        '# M1961 Fixed-DF M190 Native Replay',
        '',
        '## Decision',
        '',
        f'**{payload["contract"]["surface_name"]} gate: {decision}.**',
        '',
        'M1961 is a deterministic, train-free query policy over the frozen ',
        'raw M190 learned-impact index. It removes query atoms whose complete ',
        'corpus document-frequency ratio exceeds `0.12`; it does not modify ',
        'document support, learned impacts, checkpoint, qrels, or index rows.',
        '',
        'The threshold was selected by the historical M150 C4 evaluation. ',
        'This run is an independent fixed-policy confirmation with no modern ',
        'label-based threshold selection; it is not an unsupervised policy ',
        'discovery.',
        '',
        'The mechanism is constrained by DeepImpact/uniCOIL learned-impact ',
        'evidence and DF-FLOPS corpus-frequency analysis. Term Impact ',
        'Decomposition and Block-Max Pruning remain the engine-side ',
        'alternative when deleting high-DF query evidence is unsafe. M1961 ',
        'is not another scorer, selector, or post-hoc threshold search.',
        '',
        '## Macro Quality',
        '',
        '| Method | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB@1000 | '
        'Dense overlap@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, label in (
        ('baseline', 'M190 raw'),
        ('candidate', 'M190 raw + fixed DF=0.12'),
    ):
        values = macro[name]
        lines.append(
            f'| {label} | '
            f'{format_metric(values["ndcg_at_10"])} | '
            f'{format_metric(values["map_at_100"])} | '
            f'{format_metric(values["recall_at_100"])} | '
            f'{format_metric(values["mrr_at_20"])} | '
            f'{format_metric(values["candidate_upper_bound"])} | '
            f'{format_metric(values["dense_overlap_at_100"])} |'
        )
    delta = gates['macro_deltas']
    lines.append(
        '| Delta | '
        f'{format_metric(delta["ndcg_at_10"])} | '
        f'{format_metric(delta["map_at_100"])} | '
        f'{format_metric(delta["recall_at_100"])} | '
        f'{format_metric(delta["mrr_at_20"])} | '
        f'{format_metric(delta["candidate_upper_bound"])} | '
        f'{format_metric(delta["dense_overlap_at_100"])} |'
    )
    lines.extend([
        '',
        '## Per-Dataset Gate',
        '',
        '| Dataset | dNDCG | dMAP | dRecall | dMRR | Mean work reduction | '
        'p95 work reduction | Identity |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ])
    for row in payload['rows']:
        delta = row['delta']
        reduction = row['cost']['touch_reduction']
        lines.append(
            f'| {row["dataset"]} | '
            f'{format_metric(delta["ndcg_at_10"])} | '
            f'{format_metric(delta["map_at_100"])} | '
            f'{format_metric(delta["recall_at_100"])} | '
            f'{format_metric(delta["mrr_at_20"])} | '
            f'{reduction["mean"]:.2%} | {reduction["p95"]:.2%} | '
            f'{"PASS" if row["identity_pass"] else "FAIL"} |'
        )
    lines.extend([
        '',
        '## Contracted Gates',
        '',
        f'- Equal-dataset mean work reduction: '
        f'`{gates["macro_mean_touch_reduction"]:.2%}`.',
        f'- Equal-dataset p95 work reduction: '
        f'`{gates["macro_p95_touch_reduction"]:.2%}`.',
        f'- Query-weighted mean work reduction, diagnostic only: '
        f'`{gates["query_weighted_mean_touch_reduction"]:.2%}`.',
        f'- Macro quality floor: '
        f'`{"PASS" if gates["macro_quality_floor_pass"] else "FAIL"}`.',
        f'- At least one principal metric improves: '
        f'`{"PASS" if gates["principal_improvement"] else "FAIL"}`.',
        f'- Every row stays above the -0.01 floor: '
        f'`{"PASS" if gates["row_quality_floor_pass"] else "FAIL"}`.',
        f'- Query/index identity: '
        f'`{"PASS" if gates["identity_pass"] else "FAIL"}`.',
        f'- Overall: `{"PASS" if gates["overall_pass"] else "FAIL"}`.',
        '',
        '## Interpretation',
        '',
    ])
    if gates['overall_pass']:
        lines.extend([
            'The historical DF policy is a real Pareto improvement on this ',
            'surface. It may expand unchanged to the next contracted native ',
            'surface; no alternate threshold is selected.',
        ])
    else:
        lines.extend([
            'The fixed policy does not establish a safe Pareto improvement. ',
            'Stop M1961 without trying another threshold or training a gate.',
        ])
    return '\n'.join(lines) + '\n'


def main() -> int:
    args = parse_args()
    payload = build_payload(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_report.write_text(
        render_report(payload),
        encoding='utf-8',
    )
    print(json.dumps(payload['gates'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
