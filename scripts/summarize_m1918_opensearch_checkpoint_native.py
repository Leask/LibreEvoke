#!/usr/bin/env python3
"""Summarize M1918 native checkpoint results against frozen OpenSearch."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping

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
QUALITY_METRICS = METRICS[:4]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--candidate-root', type=Path, required=True)
    parser.add_argument('--datasets', default='fiqa,arguana,nfcorpus,scifact')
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


def aggregate(payloads: list[Mapping[str, Any]]) -> dict[str, Any]:
    latencies = [
        float(row['query_latency_ms'])
        for payload in payloads
        for row in payload['query_rows']
    ]
    return {
        **{
            metric: statistics.fmean(
                float(payload['summary'][metric]) for payload in payloads
            )
            for metric in METRICS
        },
        'query_count': sum(int(row['summary']['query_count']) for row in payloads),
        'storage_bytes': sum(
            int(row['native_storage']['total_bytes']) for row in payloads
        ),
        'query_latency_ms': latency_summary_ms(latencies),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    datasets = [value.strip() for value in args.datasets.split(',') if value.strip()]
    rows = []
    baseline_payloads = []
    candidate_payloads = []
    for dataset in datasets:
        baseline = load_payload(
            args.baseline_root / dataset / 'opensearch' / 'summary.json'
        )
        candidate = load_payload(
            args.candidate_root / dataset / 'opensearch_m1918' / 'summary.json'
        )
        if baseline['query_set'] != candidate['query_set']:
            raise ValueError(f'query-set mismatch: {dataset}')
        baseline_payloads.append(baseline)
        candidate_payloads.append(candidate)
        deltas = {
            metric: float(candidate['summary'][metric])
            - float(baseline['summary'][metric])
            for metric in METRICS
        }
        head_safe = all(
            deltas[metric] >= -0.02
            for metric in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
        )
        rows.append({
            'dataset': dataset,
            'baseline': {
                metric: float(baseline['summary'][metric]) for metric in METRICS
            },
            'candidate': {
                metric: float(candidate['summary'][metric]) for metric in METRICS
            },
            'delta': deltas,
            'row_safe': deltas['recall_at_100'] >= -0.01 and head_safe,
        })
    baseline_macro = aggregate(baseline_payloads)
    candidate_macro = aggregate(candidate_payloads)
    macro_delta = {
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
        'macro_quality_pass': all(
            macro_delta[metric] > 0.0 for metric in QUALITY_METRICS
        ),
        'row_safety_pass': all(row['row_safe'] for row in rows),
        'candidate_upper_pass': macro_delta['candidate_upper_bound'] >= -0.002,
        'dense_overlap_pass': macro_delta['dense_overlap_at_100'] >= -0.01,
        'storage_pass': storage_ratio <= 1.05,
        'latency_pass': latency_ratio <= 1.20,
    }
    passed = all(gate.values())
    return {
        'schema': 'm1918_opensearch_checkpoint_native_v1',
        'decision': (
            'authorize_broader_opensearch_parent_continuation'
            if passed
            else 'reject_native_opensearch_parent_promotion'
        ),
        'datasets': datasets,
        'rows': rows,
        'macro': {
            'baseline': baseline_macro,
            'candidate': candidate_macro,
            'delta': macro_delta,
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
        '# M1918 OpenSearch Checkpoint Native Closure',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Dataset | Surface | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['rows']:
        for surface in ('baseline', 'candidate', 'delta'):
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
