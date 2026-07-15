#!/usr/bin/env python3
"""Summarize the strict native BM25, VectorChord, and P2.1 MTEB10 matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics
from typing import Any

from summarize_p2_beir15_native_matrix import (
    METRICS,
    delta,
    load_baseline,
    load_p2,
    query_digest,
)


DATASETS = (
    'ArguAna',
    'CQADupstackGamingRetrieval',
    'CQADupstackUnixRetrieval',
    'ClimateFEVERHardNegatives',
    'FEVERHardNegatives',
    'FiQA2018',
    'HotpotQAHardNegatives',
    'SCIDOCS',
    'TRECCOVID',
    'Touche2020Retrieval.v3',
)
METHODS = ('bm25', 'dense', 'p2.1')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', required=True, type=Path)
    parser.add_argument('--p2-dir', required=True, type=Path)
    parser.add_argument('--publish-dir', required=True, type=Path)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def macro(rows: list[dict[str, Any]], method: str) -> dict[str, float]:
    return {
        metric: statistics.fmean(
            float(row['methods'][method][metric]) for row in rows
        )
        for metric in METRICS
    }


def matrix_row(label: str, values: dict[str, float]) -> str:
    return (
        f"| {label} | {values['ndcg_at_10']:.6f} | "
        f"{values['map_at_100']:.6f} | "
        f"{values['recall_at_100']:.6f} | "
        f"{values['mrr_at_20']:.6f} | "
        f"{values['candidate_upper_bound']:.6f} |"
    )


def render_markdown(payload: dict[str, Any]) -> str:
    labels = {
        'bm25': 'BM25s native',
        'dense': 'VectorChord dense',
        'p2.1': 'II42 P2.1',
    }
    lines = [
        '# II42 P2.1 Native MTEB10 Retrieval Matrix',
        '',
        'This is the established project `MTEB(eng, v2)` ten-task Retrieval '
        'surface, not every task currently published by MTEB. All three '
        'methods use the same local PostgreSQL query/qrel rows and candidate '
        'depth `k=1000`. P2.1 compiles raw query text in the native product '
        'path and queries one unified-posting index.',
        '',
        '## Macro Matrix',
        '',
        '| Method | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB@1000 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for method in METHODS:
        lines.append(matrix_row(labels[method], payload['macro'][method]))

    p2_bm25 = payload['deltas']['p2.1_minus_bm25']
    p2_dense = payload['deltas']['p2.1_minus_dense']
    lines.extend([
        '',
        '## Comparison',
        '',
        '- P2.1 minus BM25s macro: '
        f"NDCG `{p2_bm25['ndcg_at_10']:+.6f}`, "
        f"MAP `{p2_bm25['map_at_100']:+.6f}`, "
        f"Recall `{p2_bm25['recall_at_100']:+.6f}`, "
        f"MRR `{p2_bm25['mrr_at_20']:+.6f}`, "
        f"CUB `{p2_bm25['candidate_upper_bound']:+.6f}`.",
        '- P2.1 minus VectorChord macro: '
        f"NDCG `{p2_dense['ndcg_at_10']:+.6f}`, "
        f"MAP `{p2_dense['map_at_100']:+.6f}`, "
        f"Recall `{p2_dense['recall_at_100']:+.6f}`, "
        f"MRR `{p2_dense['mrr_at_20']:+.6f}`, "
        f"CUB `{p2_dense['candidate_upper_bound']:+.6f}`.",
    ])

    anomalies = payload['provenance']['dense_validation_warnings']
    if anomalies:
        joined = ', '.join(
            f"`{row['dataset']}` CUB={row['candidate_upper_bound']:.6f}"
            for row in anomalies
        )
        lines.extend([
            '',
            '## Dense Baseline Validation Warning',
            '',
            'The current deployed MTEB VectorChord path has near-empty '
            f'candidate coverage on {joined}. Fresh single-worker native '
            'queries reproduce these rows, so this is not a matrix '
            'aggregation error. Validate ANN overlap against an exact scan '
            'and repair the index or data path before interpreting relative '
            'gains against VectorChord.',
        ])
        comparable = payload['dense_comparable']
        comparable_delta = comparable['deltas']['p2.1_minus_dense']
        lines.extend([
            '',
            '### Dense-Comparable Macro',
            '',
            f"This secondary view excludes the `{len(anomalies)}` warning "
            'rows but does not replace the complete benchmark matrix.',
            '',
            '| Method | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
            '| --- | ---: | ---: | ---: | ---: | ---: |',
            matrix_row('VectorChord dense', comparable['macro']['dense']),
            matrix_row('II42 P2.1', comparable['macro']['p2.1']),
            '',
            '- P2.1 minus comparable VectorChord: '
            f"NDCG `{comparable_delta['ndcg_at_10']:+.6f}`, "
            f"MAP `{comparable_delta['map_at_100']:+.6f}`, "
            f"Recall `{comparable_delta['recall_at_100']:+.6f}`, "
            f"MRR `{comparable_delta['mrr_at_20']:+.6f}`, "
            f"CUB `{comparable_delta['candidate_upper_bound']:+.6f}`.",
        ])

    lines.extend([
        '',
        '## Full Per-Dataset Matrix',
        '',
        '| Dataset | Method | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | '
        'CUB@1000 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['datasets']:
        for method in METHODS:
            values = row['methods'][method]
            lines.append(
                f"| {row['dataset']} | {labels[method]} | "
                f"{values['ndcg_at_10']:.6f} | "
                f"{values['map_at_100']:.6f} | "
                f"{values['recall_at_100']:.6f} | "
                f"{values['mrr_at_20']:.6f} | "
                f"{values['candidate_upper_bound']:.6f} |"
            )

    engineering = payload['engineering']
    lines.extend([
        '',
        '## P2.1 Engineering',
        '',
        f"- Dataset rows: `{payload['dataset_count']}`",
        f"- Evaluated queries: `{payload['query_count']}`",
        f"- Generation shards: `{engineering['generation_count']}`",
        '- Logical payload bytes: '
        f"`{engineering['generation_payload_bytes']}`",
        '- Stored generation bytes: '
        f"`{engineering['generation_stored_bytes']}`",
        '- Mean of per-dataset mean query latency: '
        f"`{engineering['query_latency_ms_mean']:.3f} ms`",
        '- Mean of per-dataset p95 query latency: '
        f"`{engineering['query_latency_ms_p95_mean']:.3f} ms`",
        '',
        'VectorChord was evaluated single-worker because approximate search '
        'must remain reproducible on the comparison surface.',
    ])

    lines.extend(['', '## Conclusion', ''])
    if anomalies:
        lines.append(
            'The full VectorChord comparison remains provisional until the '
            'warning rows pass ANN-versus-exact validation.'
        )
    else:
        lines.append(
            'All ten VectorChord rows now have usable candidate coverage; '
            'the complete matrix is the primary comparison surface.'
        )
    lines.extend([
        '',
        'P2.1 uses a raw-text compiler and one unified-posting index. Its '
        'macro deltas against BM25s and VectorChord are reported above '
        'without excluding any dataset rows.',
    ])
    return '\n'.join(lines) + '\n'


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    baseline_elapsed = {'bm25': 0.0, 'dense': 0.0}
    for dataset in DATASETS:
        baseline_path = args.baseline_dir / f'{dataset}.json'
        bm25, bm25_ids, bm25_payload = load_baseline(
            baseline_path,
            dataset=dataset,
            require_current_contract=True,
            source='bm25',
        )
        dense, dense_ids, dense_payload = load_baseline(
            baseline_path,
            dataset=dataset,
            require_current_contract=True,
            source='dense',
        )
        key = safe_name(dataset)
        p2_path = args.p2_dir / f'{key}.json'
        publish_path = args.publish_dir / f'{key}.json'
        p2, p2_ids, engineering = load_p2(
            p2_path,
            publish_path,
            dataset=dataset,
        )
        if bm25_ids != dense_ids or bm25_ids != p2_ids:
            raise ValueError(f'{dataset}: method query IDs differ')
        baseline_elapsed['bm25'] += float(bm25_payload['elapsed_seconds'])
        baseline_elapsed['dense'] += float(dense_payload['elapsed_seconds'])
        rows.append({
            'dataset': dataset,
            'deltas': {
                'p2.1_minus_bm25': delta(p2, bm25),
                'p2.1_minus_dense': delta(p2, dense),
            },
            'engineering': engineering,
            'methods': {
                'bm25': bm25,
                'dense': dense,
                'p2.1': p2,
            },
            'provenance': {
                'baseline_path': str(baseline_path),
                'p2_path': str(p2_path),
                'publish_path': str(publish_path),
            },
            'query_count': len(p2_ids),
            'query_ids_sha256': query_digest(p2_ids),
        })

    macros = {method: macro(rows, method) for method in METHODS}
    dense_warnings = [
        {
            'candidate_upper_bound': row['methods']['dense'][
                'candidate_upper_bound'
            ],
            'dataset': row['dataset'],
        }
        for row in rows
        if row['methods']['dense']['candidate_upper_bound'] < 0.05
    ]
    warning_datasets = {row['dataset'] for row in dense_warnings}
    comparable_rows = [
        row for row in rows if row['dataset'] not in warning_datasets
    ]
    comparable_macro = {
        method: macro(comparable_rows, method) for method in METHODS
    }
    return {
        'benchmark': 'MTEB(eng, v2) established 10-task Retrieval surface',
        'candidate_k': 1000,
        'dataset_count': len(rows),
        'datasets': rows,
        'deltas': {
            'p2.1_minus_bm25': delta(macros['p2.1'], macros['bm25']),
            'p2.1_minus_dense': delta(macros['p2.1'], macros['dense']),
        },
        'dense_comparable': {
            'dataset_count': len(comparable_rows),
            'datasets': [row['dataset'] for row in comparable_rows],
            'deltas': {
                'p2.1_minus_dense': delta(
                    comparable_macro['p2.1'],
                    comparable_macro['dense'],
                ),
            },
            'macro': comparable_macro,
        },
        'engineering': {
            'baseline_elapsed_seconds': baseline_elapsed,
            'generation_count': sum(
                row['engineering']['generation_count'] for row in rows
            ),
            'generation_payload_bytes': sum(
                row['engineering']['generation_payload_bytes'] for row in rows
            ),
            'generation_stored_bytes': sum(
                row['engineering']['generation_stored_bytes'] for row in rows
            ),
            'query_latency_ms_mean': statistics.fmean(
                row['engineering']['query_latency_ms']['mean'] for row in rows
            ),
            'query_latency_ms_p95_mean': statistics.fmean(
                row['engineering']['query_latency_ms']['p95'] for row in rows
            ),
        },
        'macro': macros,
        'methods': {
            'bm25': 'II42 native BM25s index',
            'dense': 'VectorChord halfvec native index',
            'p2.1': 'II42 P2.1 unified-posting native index',
        },
        'provenance': {
            'dense_validation_warnings': dense_warnings,
        },
        'query_count': sum(row['query_count'] for row in rows),
        'schema': 'ii42_p2_1_native_mteb10_matrix_v1',
    }


def main() -> int:
    args = parse_args()
    payload = summarize(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps({
        'dataset_count': payload['dataset_count'],
        'deltas': payload['deltas'],
        'macro': payload['macro'],
        'query_count': payload['query_count'],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
