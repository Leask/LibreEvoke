#!/usr/bin/env python3
"""Summarize the common-index M1917 tri-parent native comparison."""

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
ROUTES = ('p1', 'm1914', 'opensearch')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument(
        '--datasets',
        default='fiqa,arguana,nfcorpus,scifact',
    )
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
        'dataset_count': len(payloads),
        'query_count': sum(
            int(payload['summary']['query_count']) for payload in payloads
        ),
        'query_latency_ms': latency_summary_ms(latencies),
        'storage_bytes': sum(
            int(payload['native_storage']['total_bytes'])
            for payload in payloads
        ),
    }


def dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    no_worse = all(left[metric] >= right[metric] for metric in METRICS)
    no_worse = no_worse and left['storage_bytes'] <= right['storage_bytes']
    no_worse = no_worse and (
        left['query_latency_ms']['p95']
        <= right['query_latency_ms']['p95']
    )
    strictly_better = any(left[metric] > right[metric] for metric in METRICS)
    strictly_better = strictly_better or (
        left['storage_bytes'] < right['storage_bytes']
    )
    strictly_better = strictly_better or (
        left['query_latency_ms']['p95']
        < right['query_latency_ms']['p95']
    )
    return no_worse and strictly_better


def severe_harm(delta: dict[str, float]) -> bool:
    head_harms = sum(
        delta[metric] < -0.02
        for metric in ('ndcg_at_10', 'map_at_100', 'mrr_at_20')
    )
    return delta['recall_at_100'] < -0.01 or head_harms >= 2


def build_summary(input_root: Path, datasets: list[str]) -> dict[str, Any]:
    by_route: dict[str, list[dict[str, Any]]] = {
        route: [] for route in ROUTES
    }
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        payloads = {
            route: load_payload(
                input_root / dataset / route / 'summary.json',
            )
            for route in ROUTES
        }
        query_sets = {
            json.dumps(payloads[route]['query_set'], sort_keys=True)
            for route in ROUTES
        }
        if len(query_sets) != 1:
            raise ValueError(f'query-set mismatch: {dataset}')
        route_metrics = {
            route: {
                metric: float(payloads[route]['summary'][metric])
                for metric in METRICS
            }
            for route in ROUTES
        }
        for route in ROUTES:
            by_route[route].append(payloads[route])
        rows.append({
            'dataset': dataset,
            'query_count': int(payloads['p1']['summary']['query_count']),
            'routes': route_metrics,
        })

    macro = {
        route: route_summary(by_route[route])
        for route in ROUTES
    }
    pairwise: dict[str, Any] = {}
    severe_harms: dict[str, list[str]] = {}
    for left in ROUTES:
        for right in ROUTES:
            if left == right:
                continue
            key = f'{left}_minus_{right}'
            pairwise[key] = {
                metric: macro[left][metric] - macro[right][metric]
                for metric in METRICS
            }
            severe_harms[key] = []
            for row in rows:
                delta = {
                    metric: (
                        row['routes'][left][metric]
                        - row['routes'][right][metric]
                    )
                    for metric in METRICS
                }
                if severe_harm(delta):
                    severe_harms[key].append(row['dataset'])

    frontier = [
        route
        for route in ROUTES
        if not any(
            dominates(macro[other], macro[route])
            for other in ROUTES
            if other != route
        )
    ]
    decision = (
        f'single_native_parent_candidate_{frontier[0]}'
        if len(frontier) == 1
        else 'no_single_parent_tri_parent_frontier'
    )
    return {
        'datasets': datasets,
        'decision': decision,
        'macro': macro,
        'pairwise_macro_deltas': pairwise,
        'product_frontier': frontier,
        'rows': rows,
        'schema': 'm1917_tri_parent_common_native_v1',
        'severe_row_harms': severe_harms,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# M1917 Tri-Parent Common Native Matrix',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        'All sparse routes use the same exact PostgreSQL normalized-postings',
        'backend and full official rows. This four-row result selects the next',
        'research stage; it is not a complete BEIR15 promotion.',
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
                    *(metrics[metric] for metric in METRICS),
                )
            )
    lines.extend([
        '',
        '## Macro And Native Cost',
        '',
        '| Route | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | CUB | '
        'Storage MiB | p95 ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for route in ROUTES:
        row = payload['macro'][route]
        lines.append(
            '| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | '
            '{:.6f} | {:.2f} | {:.3f} |'.format(
                route,
                *(row[metric] for metric in METRICS),
                row['storage_bytes'] / (1024 ** 2),
                row['query_latency_ms']['p95'],
            )
        )
    lines.extend([
        '',
        f"Product frontier: `{', '.join(payload['product_frontier'])}`.",
        '',
        '## Severe Row Harm',
        '',
        '```json',
        json.dumps(payload['severe_row_harms'], indent=2, sort_keys=True),
        '```',
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    datasets = [
        value.strip() for value in args.datasets.split(',') if value.strip()
    ]
    payload = build_summary(args.input_root, datasets)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
