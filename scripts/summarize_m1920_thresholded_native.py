#!/usr/bin/env python3
"""Summarize the M1920 fixed-impact OpenSearch checkpoint closure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from summarize_m1918_opensearch_checkpoint_native import (  # noqa: E402
    METRICS,
    QUALITY_METRICS,
    aggregate,
    load_payload,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--candidate-root', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa,arguana,nfcorpus,scifact')
    parser.add_argument('--threshold', type=float, default=0.05)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-md', type=Path, required=True)
    return parser.parse_args()


def metric_values(payload: Mapping[str, Any]) -> dict[str, float]:
    return {
        metric: float(payload['summary'][metric])
        for metric in METRICS
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    datasets = [value.strip() for value in args.datasets.split(',') if value.strip()]
    rows = []
    baseline_payloads = []
    raw_payloads = []
    candidate_payloads = []
    for dataset in datasets:
        baseline = load_payload(
            args.baseline_root / dataset / 'opensearch' / 'summary.json'
        )
        raw = load_payload(
            args.raw_root / dataset / 'opensearch_m1918' / 'summary.json'
        )
        candidate = load_payload(
            args.candidate_root
            / dataset
            / 'opensearch_m1920_t005'
            / 'summary.json'
        )
        if not (
            baseline['query_set'] == raw['query_set'] == candidate['query_set']
        ):
            raise ValueError(f'query-set mismatch: {dataset}')
        baseline_payloads.append(baseline)
        raw_payloads.append(raw)
        candidate_payloads.append(candidate)
        baseline_values = metric_values(baseline)
        raw_values = metric_values(raw)
        candidate_values = metric_values(candidate)
        delta = {
            metric: candidate_values[metric] - baseline_values[metric]
            for metric in METRICS
        }
        rows.append({
            'dataset': dataset,
            'baseline': baseline_values,
            'raw_checkpoint': raw_values,
            'thresholded_checkpoint': candidate_values,
            'delta': delta,
            'row_safe': (
                delta['recall_at_100'] >= -0.01
                and all(
                    delta[metric] >= -0.02
                    for metric in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
                )
            ),
        })
    baseline_macro = aggregate(baseline_payloads)
    raw_macro = aggregate(raw_payloads)
    candidate_macro = aggregate(candidate_payloads)
    delta = {
        metric: candidate_macro[metric] - baseline_macro[metric]
        for metric in METRICS
    }
    storage_ratio = candidate_macro['storage_bytes'] / max(
        baseline_macro['storage_bytes'],
        1,
    )
    latency_ratio = (
        candidate_macro['query_latency_ms']['p95']
        / max(baseline_macro['query_latency_ms']['p95'], 1.0e-9)
    )
    gate = {
        'macro_quality_pass': all(delta[metric] > 0.0 for metric in QUALITY_METRICS),
        'row_safety_pass': all(row['row_safe'] for row in rows),
        'candidate_upper_pass': delta['candidate_upper_bound'] >= -0.002,
        'dense_overlap_pass': delta['dense_overlap_at_100'] >= -0.01,
        'storage_pass': storage_ratio <= 1.05,
        'latency_pass': latency_ratio <= 1.20,
    }
    passed = all(gate.values())
    return {
        'schema': 'm1920_fixed_impact_native_v1',
        'decision': (
            'promote_thresholded_opensearch_checkpoint'
            if passed
            else 'reject_thresholded_checkpoint_promotion'
        ),
        'threshold': args.threshold,
        'datasets': datasets,
        'rows': rows,
        'macro': {
            'baseline': baseline_macro,
            'raw_checkpoint': raw_macro,
            'thresholded_checkpoint': candidate_macro,
            'delta': delta,
        },
        'cost_ratios': {
            'storage': storage_ratio,
            'latency_p95': latency_ratio,
        },
        'gate': gate,
        'pass': passed,
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1920 Fixed-Impact Checkpoint Native Closure',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        f"Global qrels-free impact floor: `{payload['threshold']}`.",
        '',
        '| Dataset | Surface | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['rows']:
        for surface in (
            'baseline',
            'raw_checkpoint',
            'thresholded_checkpoint',
            'delta',
        ):
            values = row[surface]
            lines.append(
                '| {} | {} | {} |'.format(
                    row['dataset'],
                    surface,
                    ' | '.join(f'{values[metric]:.6f}' for metric in METRICS),
                )
            )
    lines.extend([
        '',
        '## Gate',
        '',
        '```json',
        json.dumps(payload['gate'], indent=2, sort_keys=True),
        '```',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    payload = run(args)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render(payload), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
