#!/usr/bin/env python3
"""Aggregate one fixed M1971 compact-dense correction policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Sequence


METRICS = ('ndcg@10', 'map@100', 'recall@100', 'mrr@20')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Summarize one fixed M1971 policy across datasets.',
    )
    parser.add_argument('--summary', action='append', type=Path, required=True)
    parser.add_argument('--dimension', type=int, required=True)
    parser.add_argument('--quantization', required=True)
    parser.add_argument('--dense-weight', type=float, required=True)
    parser.add_argument('--protected-head', type=int, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--output-markdown', type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {
        metric: statistics.fmean(float(row[metric]) for row in rows)
        for metric in METRICS
    }


def select_variant(
    payload: dict[str, Any],
    *,
    dimension: int,
    quantization: str,
    dense_weight: float,
    protected_head: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    variants = [
        row
        for row in payload['variants']
        if int(row['dimension']) == dimension
        and str(row['quantization']) == quantization
    ]
    if len(variants) != 1:
        raise ValueError(
            f"{payload['dataset']}: expected one compact variant, "
            f'found {len(variants)}'
        )
    fused = [
        row
        for row in variants[0]['fixed_hybrid_plus_compact']
        if abs(float(row['dense_weight']) - dense_weight) <= 1.0e-12
        and int(row['protected_head']) == protected_head
    ]
    if len(fused) != 1:
        raise ValueError(
            f"{payload['dataset']}: expected one fused policy, "
            f'found {len(fused)}'
        )
    return variants[0], fused[0]


def row_passes(delta: dict[str, float]) -> bool:
    return (
        abs(float(delta['ndcg@10'])) <= 1.0e-12
        and abs(float(delta['mrr@20'])) <= 1.0e-12
        and float(delta['recall@100']) >= 0.0
        and float(delta['map@100']) >= -0.002
    )


def aggregate(args: argparse.Namespace) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in args.summary:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if payload.get('schema') != 'm1971_compact_dense_fusion_oracle_v1':
            raise ValueError(f'{path}: unexpected schema')
        dataset = str(payload['dataset'])
        if dataset in seen:
            raise ValueError(f'duplicate dataset: {dataset}')
        seen.add(dataset)
        variant, fused = select_variant(
            payload,
            dimension=args.dimension,
            quantization=args.quantization,
            dense_weight=args.dense_weight,
            protected_head=args.protected_head,
        )
        baseline = payload['source_baselines']['m190_latent_bm25_w050']
        delta = fused['delta_vs_fixed_hybrid']
        documents = int(payload['counts']['documents'])
        bytes_per_document = int(variant['bytes_per_document_payload'])
        rows.append(
            {
                'dataset': dataset,
                'documents': documents,
                'queries': int(payload['counts']['queries']),
                'candidate_upper_bound': float(
                    payload['candidate_policy']['candidate_upper_bound']
                ),
                'baseline_metrics': {
                    metric: float(baseline[metric]) for metric in METRICS
                },
                'corrected_metrics': {
                    metric: float(fused['metrics'][metric])
                    for metric in METRICS
                },
                'delta_vs_baseline': {
                    metric: float(delta[metric]) for metric in METRICS
                },
                'bytes_per_document': bytes_per_document,
                'corpus_payload_bytes': documents * bytes_per_document,
                'mean_candidate_payload_bytes': float(
                    variant['mean_payload_bytes_per_query']
                ),
                'score_latency_ms': variant['score_latency_ms'],
                'passes_fixed_policy_gate': row_passes(delta),
                'source': {
                    'path': str(path),
                    'sha256': sha256_file(path),
                },
            }
        )
    rows.sort(key=lambda row: row['dataset'])
    baseline_rows = [row['baseline_metrics'] for row in rows]
    corrected_rows = [row['corrected_metrics'] for row in rows]
    delta_rows = [row['delta_vs_baseline'] for row in rows]
    return {
        'schema': 'm1971_compact_dense_fusion_matrix_v1',
        'policy': {
            'dimension': args.dimension,
            'quantization': args.quantization,
            'dense_weight': args.dense_weight,
            'protected_head': args.protected_head,
            'selection': 'fixed before aggregate; qrels used for metrics only',
        },
        'datasets': rows,
        'macro': {
            'baseline_metrics': mean_metrics(baseline_rows),
            'corrected_metrics': mean_metrics(corrected_rows),
            'delta_vs_baseline': mean_metrics(delta_rows),
            'candidate_upper_bound': statistics.fmean(
                row['candidate_upper_bound'] for row in rows
            ),
            'rows_passing_fixed_policy_gate': sum(
                bool(row['passes_fixed_policy_gate']) for row in rows
            ),
            'rows': len(rows),
            'max_score_p95_ms': max(
                float(row['score_latency_ms']['p95']) for row in rows
            ),
            'total_corpus_payload_bytes': sum(
                int(row['corpus_payload_bytes']) for row in rows
            ),
        },
    }


def markdown(payload: dict[str, Any]) -> str:
    policy = payload['policy']
    lines = [
        '# M1971 fixed compact-dense fusion matrix',
        '',
        (
            f"Policy: {policy['dimension']}d {policy['quantization']}, "
            f"dense weight {policy['dense_weight']}, protected head "
            f"{policy['protected_head']}."
        ),
        '',
        '| Dataset | Bytes/doc | NDCG d | MAP d | Recall d | MRR d | Pass |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for row in payload['datasets']:
        delta = row['delta_vs_baseline']
        lines.append(
            f"| {row['dataset']} | {row['bytes_per_document']} | "
            f"{delta['ndcg@10']:+.6f} | {delta['map@100']:+.6f} | "
            f"{delta['recall@100']:+.6f} | {delta['mrr@20']:+.6f} | "
            f"{'yes' if row['passes_fixed_policy_gate'] else 'no'} |"
        )
    macro = payload['macro']
    delta = macro['delta_vs_baseline']
    lines.extend(
        [
            '',
            (
                f"Macro delta: NDCG {delta['ndcg@10']:+.6f}, "
                f"MAP {delta['map@100']:+.6f}, "
                f"Recall {delta['recall@100']:+.6f}, "
                f"MRR {delta['mrr@20']:+.6f}."
            ),
            (
                f"Gate: {macro['rows_passing_fixed_policy_gate']}/"
                f"{macro['rows']} rows; maximum scoring p95 "
                f"{macro['max_score_p95_ms']:.3f} ms."
            ),
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
    args = parse_args()
    payload = aggregate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    args.output_markdown.write_text(markdown(payload), encoding='utf-8')
    print(json.dumps(payload['macro'], indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
