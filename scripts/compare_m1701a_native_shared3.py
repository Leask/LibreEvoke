#!/usr/bin/env python3
"""Compare M1701A and frozen-root exact native shared3 results."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Mapping


SCHEMA = 'm1701a_native_shared3_comparison_v1'
QUALITY_FIELDS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
)
COST_FIELDS = {
    'document_surface': ('mean_nonzero', 'p95_nonzero', 'max_df_ratio'),
    'query_surface': ('mean_nonzero', 'p95_nonzero', 'max_df_ratio'),
    'cost': (
        'decoded_postings',
        'bitset_word_ops',
        'documents_finalized',
        'full_postings',
    ),
    'dataset': ('metadata_bytes_estimate',),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root-summary', type=Path, required=True)
    parser.add_argument('--candidate-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        payload = json.load(handle)
    if payload.get('schema') != 'm1640_splade_engine_control_v2':
        raise ValueError(f'unexpected native schema: {path}')
    return payload


def safe_ratio(value: float, root: float) -> float:
    if root <= 0.0:
        return 1.0 if value <= root else float('inf')
    return value / root


def dataset_map(payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(row['dataset']): row for row in payload['datasets']}


def nested_value(row: Mapping[str, Any], group: str, field: str) -> float:
    if group == 'dataset':
        return float(row[field])
    return float(row[group][field])


def compare(
    root: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    root_rows = dataset_map(root)
    candidate_rows = dataset_map(candidate)
    if set(root_rows) != {'nfcorpus', 'scifact', 'fiqa'}:
        raise ValueError('root summary is not the locked shared3 surface')
    if set(candidate_rows) != set(root_rows):
        raise ValueError('candidate datasets differ from frozen shared3')
    rows = []
    for dataset in sorted(root_rows):
        root_row = root_rows[dataset]
        candidate_row = candidate_rows[dataset]
        quality = {
            field: {
                'root': float(root_row['splade']['quality'][field]),
                'candidate': float(candidate_row['splade']['quality'][field]),
                'delta': (
                    float(candidate_row['splade']['quality'][field])
                    - float(root_row['splade']['quality'][field])
                ),
            }
            for field in QUALITY_FIELDS
        }
        costs = {}
        for group, fields in COST_FIELDS.items():
            for field in fields:
                name = f'{group}.{field}'
                root_value = nested_value(root_row, group, field)
                candidate_value = nested_value(candidate_row, group, field)
                costs[name] = {
                    'root': root_value,
                    'candidate': candidate_value,
                    'ratio': safe_ratio(candidate_value, root_value),
                }
        rows.append(
            {
                'dataset': dataset,
                'quality': quality,
                'cost': costs,
                'parity_ratio': float(candidate_row['parity_ratio']),
            }
        )
    macro = {
        field: statistics.fmean(row['quality'][field]['delta'] for row in rows)
        for field in QUALITY_FIELDS
    }
    maximum_cost_ratio = max(
        metric['ratio']
        for row in rows
        for metric in row['cost'].values()
    )
    checks = {
        'macro_quality_nonnegative': all(value >= 0.0 for value in macro.values()),
        'row_quality_floor': all(
            row['quality'][field]['delta'] >= -0.01
            for row in rows
            for field in QUALITY_FIELDS
        ),
        'exact_parity': all(row['parity_ratio'] == 1.0 for row in rows),
        'cost_floor': maximum_cost_ratio <= 1.15,
    }
    return {
        'pass': all(checks.values()),
        'checks': checks,
        'rows': rows,
        'macro_delta': macro,
        'maximum_cost_ratio': maximum_cost_ratio,
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = [
        '# M1701A Native Shared3 Comparison',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        '| Dataset | NDCG delta | MAP delta | Recall delta | MRR delta | CUB delta | Parity |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['gate']['rows']:
        quality = row['quality']
        lines.append(
            f"| {row['dataset']} | "
            f"{quality['ndcg_at_10']['delta']:+.6f} | "
            f"{quality['map_at_100']['delta']:+.6f} | "
            f"{quality['recall_at_100']['delta']:+.6f} | "
            f"{quality['mrr_at_20']['delta']:+.6f} | "
            f"{quality['candidate_upper_bound']['delta']:+.6f} | "
            f"{row['parity_ratio']:.6f} |"
        )
    lines.extend(
        [
            '',
            f"Maximum cost ratio: `{payload['gate']['maximum_cost_ratio']:.6f}`",
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    root = load(args.root_summary)
    candidate = load(args.candidate_summary)
    gate = compare(root, candidate)
    decision = (
        'authorize_m1701a_full_fiqa_native'
        if gate['pass'] else 'stop_m1701a_at_native_shared3'
    )
    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'inputs': {
            'root_summary': str(args.root_summary.resolve()),
            'candidate_summary': str(args.candidate_summary.resolve()),
        },
        'gate': gate,
    }
    args.output_dir.mkdir(parents=True)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        render(payload),
        encoding='utf-8',
    )
    print(decision)


if __name__ == '__main__':
    main()
