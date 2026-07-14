#!/usr/bin/env python3
"""Summarize the common-index P1 versus M1914 native comparison."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_p1_native_atoms_pg import latency_summary_ms  # noqa: E402


METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'dense_overlap_at_100',
    'candidate_upper_bound',
)
ROUTES = ('p1', 'm1914')
REFERENCE_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='fiqa,arguana,nfcorpus,scifact',
    )
    parser.add_argument('--m1914-reference-root', type=Path)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def load_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or not isinstance(
        payload.get('summary'),
        dict,
    ):
        raise ValueError(f'invalid native result: {path}')
    return payload


def route_summary(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    if any(
        int(payload['summary']['query_count']) <= 0
        for payload in payloads
    ):
        raise ValueError('M1916 results must contain evaluated queries')
    metrics = {
        metric: statistics.fmean(
            float(payload['summary'][metric]) for payload in payloads
        )
        for metric in METRICS
    }
    latencies = [
        float(row['query_latency_ms'])
        for payload in payloads
        for row in payload['query_rows']
    ]
    storage_bytes = sum(
        int(payload['native_storage']['total_bytes'])
        for payload in payloads
    )
    return {
        **metrics,
        'dataset_count': len(payloads),
        'query_count': sum(
            int(payload['summary']['query_count']) for payload in payloads
        ),
        'query_latency_ms': latency_summary_ms(latencies),
        'storage_bytes': storage_bytes,
    }


def severe_row_harm(delta: dict[str, float]) -> bool:
    head_harms = sum(
        delta[metric] < -0.02
        for metric in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
    )
    return delta['recall_at_100'] < -0.01 or head_harms >= 2


def decision_for(
    macro_delta: dict[str, float],
    rows: list[dict[str, Any]],
    cost_ratio: float,
    latency_ratio: float,
    reference_parity: bool,
) -> tuple[str, dict[str, Any]]:
    quality_checks = {
        'candidate_upper_bound_floor': (
            macro_delta['candidate_upper_bound'] >= -0.002
        ),
        'map_floor': macro_delta['map_at_100'] >= -0.01,
        'mrr_floor': macro_delta['mrr_at_20'] >= -0.01,
        'ndcg_floor': macro_delta['ndcg_at_10'] >= -0.01,
        'recall_floor': macro_delta['recall_at_100'] >= -0.002,
    }
    severe_harms = [
        row['dataset']
        for row in rows
        if severe_row_harm(row['delta_m1914_minus_p1'])
    ]
    checks = {
        **quality_checks,
        'm1914_reference_parity': reference_parity,
        'no_severe_row_harm': not severe_harms,
        'normalized_storage_ratio_le_1p60': cost_ratio <= 1.60,
        'indexed_p95_ratio_le_1p60': latency_ratio <= 1.60,
    }
    if all(checks.values()):
        decision = 'authorize_m1914_stage2_retrieval_residual'
    elif (
        quality_checks['candidate_upper_bound_floor']
        and quality_checks['recall_floor']
    ):
        decision = 'repair_m1914_first_stage_before_stage2'
    else:
        decision = 'retain_p1_first_stage_do_not_start_m1914_stage2'
    return decision, {
        'checks': checks,
        'severe_row_harms': severe_harms,
    }


def build_summary(
    *,
    input_root: Path,
    datasets: list[str],
    m1914_reference_root: Path | None = None,
) -> dict[str, Any]:
    payloads: dict[str, list[dict[str, Any]]] = {
        route: [] for route in ROUTES
    }
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        dataset_payloads = {
            route: load_payload(input_root / dataset / route / 'summary.json')
            for route in ROUTES
        }
        query_sets = {
            route: dataset_payloads[route]['query_set']
            for route in ROUTES
        }
        if query_sets['p1'] != query_sets['m1914']:
            raise ValueError(f'query-set mismatch: {dataset}')
        for route in ROUTES:
            payloads[route].append(dataset_payloads[route])
        route_metrics = {
            route: {
                metric: float(dataset_payloads[route]['summary'][metric])
                for metric in METRICS
            }
            for route in ROUTES
        }
        rows.append({
            'dataset': dataset,
            'delta_m1914_minus_p1': {
                metric: route_metrics['m1914'][metric]
                - route_metrics['p1'][metric]
                for metric in METRICS
            },
            'query_count': int(query_sets['p1']['query_count']),
            'routes': route_metrics,
        })

    macro = {
        route: route_summary(payloads[route])
        for route in ROUTES
    }
    macro_delta = {
        metric: macro['m1914'][metric] - macro['p1'][metric]
        for metric in METRICS
    }
    cost_ratio = (
        macro['m1914']['storage_bytes']
        / max(macro['p1']['storage_bytes'], 1)
    )
    latency_ratio = (
        macro['m1914']['query_latency_ms']['p95']
        / max(macro['p1']['query_latency_ms']['p95'], 1.0e-9)
    )
    reference_rows: list[dict[str, Any]] = []
    if m1914_reference_root is not None:
        for row in rows:
            reference_path = (
                m1914_reference_root / row['dataset'] / 'summary.json'
            )
            reference_payload = json.loads(
                reference_path.read_text(encoding='utf-8')
            )
            reference = reference_payload.get('quality')
            if not isinstance(reference, dict):
                raise ValueError(
                    f"missing M1914 quality reference: {row['dataset']}"
                )
            deltas = {
                metric: row['routes']['m1914'][metric]
                - float(reference[metric])
                for metric in REFERENCE_METRICS
            }
            reference_rows.append({
                'dataset': row['dataset'],
                'metric_deltas': deltas,
                'maximum_absolute_delta': max(
                    abs(value) for value in deltas.values()
                ),
            })
    maximum_reference_delta = max(
        (
            row['maximum_absolute_delta']
            for row in reference_rows
        ),
        default=0.0,
    )
    reference_parity = maximum_reference_delta <= 1.0e-12
    decision, gate = decision_for(
        macro_delta,
        rows,
        cost_ratio,
        latency_ratio,
        reference_parity,
    )
    return {
        'cost_ratio_m1914_over_p1': cost_ratio,
        'datasets': datasets,
        'decision': decision,
        'gate': gate,
        'latency_p95_ratio_m1914_over_p1': latency_ratio,
        'macro': macro,
        'macro_delta_m1914_minus_p1': macro_delta,
        'rows': rows,
        'm1914_reference_parity': {
            'maximum_absolute_delta': maximum_reference_delta,
            'pass': reference_parity,
            'rows': reference_rows,
        },
        'schema': 'm1916_p1_m1914_common_native_v1',
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M1916 P1 versus M1914 Common Native Matrix',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        'All rows use the same PostgreSQL normalized-postings backend, native',
        'qrels, candidate-k 1000, and no BM25 or dataset-specific tuning.',
        'This is a four-row full-corpus comparison, not a complete BEIR15',
        'generalization claim. Quality macro values are dataset-weighted;',
        'latency percentiles are query-weighted.',
        '',
        '## Per-dataset Quality',
        '',
        '| Dataset | Route | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['rows']:
        for route in ROUTES:
            metrics = row['routes'][route]
            lines.append(
                '| {} | {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | '
                '{:.6f} | {:.6f} |'.format(
                    row['dataset'],
                    route,
                    metrics['ndcg_at_10'],
                    metrics['map_at_100'],
                    metrics['recall_at_100'],
                    metrics['mrr_at_20'],
                    metrics['dense_overlap_at_100'],
                    metrics['candidate_upper_bound'],
                )
            )

    lines.extend([
        '',
        '## M1914 Minus P1',
        '',
        '| Dataset | dNDCG@10 | dMAP@100 | dR@100 | dMRR@20 | dO@100 | '
        'dCUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['rows']:
        delta = row['delta_m1914_minus_p1']
        lines.append(
            '| {} | {:+.6f} | {:+.6f} | {:+.6f} | {:+.6f} | '
            '{:+.6f} | {:+.6f} |'.format(
                row['dataset'],
                delta['ndcg_at_10'],
                delta['map_at_100'],
                delta['recall_at_100'],
                delta['mrr_at_20'],
                delta['dense_overlap_at_100'],
                delta['candidate_upper_bound'],
            )
        )

    lines.extend([
        '',
        '## Macro And Cost',
        '',
        '| Route | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB | '
        'Storage | p95 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for route in ROUTES:
        row = payload['macro'][route]
        lines.append(
            '| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | '
            '{:.6f} | {} | {:.3f} ms |'.format(
                route,
                row['ndcg_at_10'],
                row['map_at_100'],
                row['recall_at_100'],
                row['mrr_at_20'],
                row['dense_overlap_at_100'],
                row['candidate_upper_bound'],
                row['storage_bytes'],
                row['query_latency_ms']['p95'],
            )
        )
    delta = payload['macro_delta_m1914_minus_p1']
    lines.append(
        '| M1914-P1 | {:+.6f} | {:+.6f} | {:+.6f} | {:+.6f} | '
        '{:+.6f} | {:+.6f} | - | - |'.format(
            delta['ndcg_at_10'],
            delta['map_at_100'],
            delta['recall_at_100'],
            delta['mrr_at_20'],
            delta['dense_overlap_at_100'],
            delta['candidate_upper_bound'],
        )
    )
    lines.extend([
        '',
        f"- Storage ratio M1914/P1: `{payload['cost_ratio_m1914_over_p1']:.3f}`",
        '- Indexed p95 ratio M1914/P1: '
        f"`{payload['latency_p95_ratio_m1914_over_p1']:.3f}`",
        '- Severe row harms: '
        f"`{payload['gate']['severe_row_harms']}`",
        '- M1914 existing-BMP maximum metric delta: '
        f"`{payload['m1914_reference_parity']['maximum_absolute_delta']:.3g}`",
        '',
        '## Gate',
        '',
        *[
            f'- {key}: `{value}`'
            for key, value in payload['gate']['checks'].items()
        ],
        '',
        '## Interpretation',
        '',
    ])
    if payload['decision'].startswith('retain_p1'):
        lines.extend([
            'P1 remains the frozen first-stage product baseline. M1914 is not',
            'authorized as its replacement for second-stage training because',
            'the candidate/Recall floors and row-safety gate fail. Its much',
            'lower indexed latency and positive NFCorpus/Scifact rows remain',
            'useful learned-sparse control evidence, not a promotion result.',
            '',
        ])
    elif payload['decision'].startswith('repair_m1914'):
        lines.extend([
            'M1914 preserves candidate coverage but needs first-stage ranking',
            'repair before any second-stage retrieval objective is introduced.',
            '',
        ])
    else:
        lines.extend([
            'M1914 passes the locked common-index gate and may proceed to a',
            'separately contracted second-stage retrieval-residual experiment.',
            '',
        ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = [
        value.strip()
        for value in args.datasets.split(',')
        if value.strip()
    ]
    payload = build_summary(
        input_root=args.input_root,
        datasets=datasets,
        m1914_reference_root=args.m1914_reference_root,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(
        render_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'decision': payload['decision'],
        'output_json': str(args.output_json),
        'output_md': str(args.output_md),
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
