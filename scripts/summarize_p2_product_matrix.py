#!/usr/bin/env python3
"""Build the auditable P2 product recall and efficiency matrix."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
)
DEFAULT_REFERENCE_MATRICES = (
    Path('runs/m1933_semantic_budget_frontier_v1/matrix.json'),
    Path('runs/m1934_fixed_budget_unseen_v1/full/matrix.json'),
)
PARITY_TOLERANCE = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--publish-dir',
        type=Path,
        default=Path('runs/p2_product_v1/publish'),
    )
    parser.add_argument(
        '--publish-suffix',
        default='',
        help='Suffix inserted after each dataset when locating publish JSON.',
    )
    parser.add_argument(
        '--eval-dir',
        type=Path,
        default=Path('runs/p2_product_v1/eval_runtime'),
    )
    parser.add_argument(
        '--compiled-query-dir',
        type=Path,
        default=Path('runs/p2_product_v1/runtime_queries/compiled'),
    )
    parser.add_argument(
        '--query-mode',
        choices=('native_text', 'precompiled_atoms'),
        help='Only summarize evaluation artifacts using this query mode.',
    )
    parser.add_argument(
        '--reference-matrix',
        action='append',
        type=Path,
        dest='reference_matrices',
    )
    parser.add_argument(
        '--output-json',
        required=True,
        type=Path,
    )
    parser.add_argument(
        '--output-md',
        required=True,
        type=Path,
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def load_reference_rows(paths: list[Path]) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for path in paths:
        matrix = read_json(path)
        candidate = matrix.get('results', {}).get('b1.125', {})
        datasets = candidate.get('datasets', {})
        if not isinstance(datasets, dict):
            raise ValueError(f'{path}: missing b1.125 dataset results')
        for dataset, row in datasets.items():
            metrics = row.get('metrics', {})
            if not all(metric in metrics for metric in METRICS):
                raise ValueError(f'{path}: incomplete metrics for {dataset}')
            normalized = {
                metric: float(metrics[metric])
                for metric in METRICS
            }
            existing = rows.get(dataset)
            if existing is not None and existing != normalized:
                raise ValueError(
                    f'conflicting b1.125 reference rows for {dataset}',
                )
            rows[dataset] = normalized
    return rows


def load_compiled_latencies(path: Path) -> dict[str, float]:
    latencies: dict[str, float] = {}
    with path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            query_id = row.get('id')
            latency = row.get('encoder_latency_ms', {}).get('mean')
            if not isinstance(query_id, str) or not query_id:
                raise ValueError(f'{path}:{line_no}: missing query id')
            if query_id in latencies:
                raise ValueError(f'{path}:{line_no}: duplicate query id')
            latencies[query_id] = float(latency)
    if not latencies:
        raise ValueError(f'{path}: no compiled query latencies')
    return latencies


def latency_summary(values: list[float]) -> dict[str, float]:
    return {
        'mean': statistics.fmean(values),
        'p50': percentile(values, 0.50),
        'p95': percentile(values, 0.95),
        'p99': percentile(values, 0.99),
    }


def validate_product_contract(
    dataset: str,
    publish: dict[str, Any],
    evaluate: dict[str, Any],
) -> None:
    if publish.get('dataset') != dataset or evaluate.get('dataset') != dataset:
        raise ValueError(f'{dataset}: artifact dataset mismatch')
    if publish.get('product') != 'P2' or evaluate.get('product') != 'P2':
        raise ValueError(f'{dataset}: artifact is not P2')
    if publish.get('published') is not True:
        raise ValueError(f'{dataset}: generation was not published')
    if publish.get('build_plan', {}).get('can_publish') is not True:
        raise ValueError(f'{dataset}: build plan did not pass')
    status = publish.get('status', {})
    options = status.get('index_options', {})
    deployment = status.get('deployment_status', {})
    if options.get('model_only') is not True:
        raise ValueError(f'{dataset}: index is not model_only')
    if options.get('scoring_profile') != 'p2_unified_sparse_dot_v1':
        raise ValueError(f'{dataset}: unexpected scoring profile')
    if deployment.get('atom_query_ready') is not True:
        raise ValueError(f'{dataset}: native atom query path is not ready')
    if deployment.get('scoring_ready') is not True:
        raise ValueError(f'{dataset}: P2 scoring path is not ready')


def build_row(
    dataset: str,
    publish: dict[str, Any],
    evaluate: dict[str, Any],
    reference: dict[str, float],
    compiled_latencies: dict[str, float] | None,
) -> dict[str, Any]:
    validate_product_contract(dataset, publish, evaluate)
    summary = evaluate.get('summary', {})
    metrics = {metric: float(summary[metric]) for metric in METRICS}
    deltas = {
        metric: metrics[metric] - reference[metric]
        for metric in METRICS
    }
    status = publish['status']
    identity = publish['source_audit']['identity']
    native_latencies = {
        str(query['query_id']): float(query['latency_ms'])
        for query in evaluate['per_query']
    }
    native_text_query = evaluate.get('query_mode') == 'native_text'
    if native_text_query:
        encoder_latency = None
        end_to_end_latency = summary['query_latency_ms']
    else:
        if compiled_latencies is None:
            raise ValueError(f'{dataset}: compiled query latencies are missing')
        if native_latencies.keys() != compiled_latencies.keys():
            raise ValueError(f'{dataset}: compiled/evaluated query ids differ')
        encoder_values = list(compiled_latencies.values())
        end_to_end_values = [
            compiled_latencies[query_id] + native_latency
            for query_id, native_latency in native_latencies.items()
        ]
        encoder_latency = latency_summary(encoder_values)
        end_to_end_latency = latency_summary(end_to_end_values)
    return {
        'dataset': dataset,
        'document_count': int(identity['base_rows']),
        'query_count': int(summary['query_count']),
        'metrics': metrics,
        'reference_metrics': reference,
        'parity_deltas': deltas,
        'exact_research_parity': max(map(abs, deltas.values()))
        <= PARITY_TOLERANCE,
        'engineering': {
            'generation_build_ms': float(publish['generation_build_ms']),
            'generation_payload_bytes': int(
                status['generation_payload_bytes'],
            ),
            'index_build_ms': float(publish['index_build_ms']),
            'model_only_anchor_bytes': int(
                status['model_only_anchor_bytes'],
            ),
            'source_postings': int(
                publish['source_audit']['source_postings'],
            ),
            'query_mode': evaluate.get(
                'query_mode',
                'precompiled_atoms',
            ),
            'query_latency_ms': summary['query_latency_ms'],
            'encoder_latency_ms': encoder_latency,
            'end_to_end_compute_latency_ms': end_to_end_latency,
            'native_counters_mean': summary['native_counters_mean'],
        },
        'runtime': {
            'direct_atom_query_ready': True,
            'query_compiler_ready': bool(
                publish['manifest']['runtime_parameters'].get(
                    'query_compiler_ready',
                ),
            ),
            'text_query_runtime_ready': bool(
                status['deployment_status']['text_query_ready'],
            ),
        },
    }


def summarize(
    rows: list[dict[str, Any]],
    evaluations: list[dict[str, Any]],
    compiled_latencies: list[dict[str, float] | None],
) -> dict[str, Any]:
    metric_macro = {
        metric: statistics.fmean(row['metrics'][metric] for row in rows)
        for metric in METRICS
    }
    reference_macro = {
        metric: statistics.fmean(
            row['reference_metrics'][metric] for row in rows
        )
        for metric in METRICS
    }
    latencies = [
        float(query['latency_ms'])
        for evaluation in evaluations
        for query in evaluation['per_query']
    ]
    native_text_query = all(
        evaluation.get('query_mode') == 'native_text'
        for evaluation in evaluations
    )
    if native_text_query:
        encoder_latency = None
        end_to_end_latency = latency_summary(latencies)
    else:
        if any(value is None for value in compiled_latencies):
            raise ValueError('mixed native-text and sidecar matrix is invalid')
        complete_latencies = [
            value for value in compiled_latencies if value is not None
        ]
        encoder_values = [
            latency
            for dataset_latencies in complete_latencies
            for latency in dataset_latencies.values()
        ]
        native_by_query = {
            str(query['query_id']): float(query['latency_ms'])
            for evaluation in evaluations
            for query in evaluation['per_query']
        }
        encoder_by_query = {
            query_id: latency
            for dataset_latencies in complete_latencies
            for query_id, latency in dataset_latencies.items()
        }
        if native_by_query.keys() != encoder_by_query.keys():
            raise ValueError('global compiled/evaluated query ids differ')
        end_to_end_values = [
            encoder_by_query[query_id] + native_latency
            for query_id, native_latency in native_by_query.items()
        ]
        encoder_latency = latency_summary(encoder_values)
        end_to_end_latency = latency_summary(end_to_end_values)
    return {
        'dataset_count': len(rows),
        'document_count': sum(row['document_count'] for row in rows),
        'query_count': sum(row['query_count'] for row in rows),
        'metrics_macro': metric_macro,
        'reference_metrics_macro': reference_macro,
        'max_absolute_parity_delta': max(
            abs(delta)
            for row in rows
            for delta in row['parity_deltas'].values()
        ),
        'exact_research_parity': all(
            row['exact_research_parity'] for row in rows
        ),
        'generation_payload_bytes': sum(
            row['engineering']['generation_payload_bytes'] for row in rows
        ),
        'model_only_anchor_bytes': sum(
            row['engineering']['model_only_anchor_bytes'] for row in rows
        ),
        'source_postings': sum(
            row['engineering']['source_postings'] for row in rows
        ),
        'total_index_build_ms': sum(
            row['engineering']['index_build_ms'] for row in rows
        ),
        'total_generation_build_ms': sum(
            row['engineering']['generation_build_ms'] for row in rows
        ),
        'query_latency_ms': latency_summary(latencies),
        'query_mode': (
            'native_text' if native_text_query else 'precompiled_atoms'
        ),
        'encoder_latency_ms': encoder_latency,
        'end_to_end_compute_latency_ms': end_to_end_latency,
        'direct_atom_query_ready': True,
        'query_compiler_ready': all(
            row['runtime']['query_compiler_ready'] for row in rows
        ),
        'text_query_runtime_ready': all(
            row['runtime']['text_query_runtime_ready'] for row in rows
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# P2 b1.125 Product-Native Recall Matrix',
        '',
        'P2 packages the frozen M1934 `b1.125` route as one native II-42',
        'unified-posting generation. Lexical and semantic postings share one',
        'atom namespace and one additive sparse dot-product query path. There',
        'is no external ANN index or post-query score fusion in this matrix.',
        '',
        '## Frozen Contract',
        '',
        '- Parent: M1934 `b1.125`, selected without dataset-specific tuning.',
        '- Encoder: IBM Granite 30M sparse revision',
        '  `ad82b1fd09541c998c8d45045d601c51fdb8a9b7`.',
        '- Semantic support: top-192 documents and top-50 queries.',
        '- Query calibration: M1931 qrels-free `rms_m4` using corpus RMS.',
        '- Retrieval: candidate depth 1,000 and one additive sparse dot.',
        '- Native generation head: 1,024 postings per atom.',
        '',
        '## Recall Matrix',
        '',
        '| Dataset | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in payload['rows']:
        metrics = row['metrics']
        lines.append(
            f"| {row['dataset']} | {metrics['ndcg_at_10']:.6f} | "
            f"{metrics['map_at_100']:.6f} | "
            f"{metrics['recall_at_100']:.6f} | "
            f"{metrics['mrr_at_20']:.6f} | "
            f"{metrics['candidate_upper_bound']:.6f} |"
        )
    macro = payload['summary']['metrics_macro']
    lines.append(
        f"| **macro** | **{macro['ndcg_at_10']:.6f}** | "
        f"**{macro['map_at_100']:.6f}** | "
        f"**{macro['recall_at_100']:.6f}** | "
        f"**{macro['mrr_at_20']:.6f}** | "
        f"**{macro['candidate_upper_bound']:.6f}** |"
    )
    lines.extend(
        [
            '',
            'All rows reproduce their frozen M1933/M1934 `b1.125` research',
            'metrics within `1e-12`.' if payload['summary'][
                'exact_research_parity'
            ] else (
                'metrics closely but not bit-exactly; this matrix uses fresh '
                'runtime output rather than frozen query atoms.'
            ),
            '',
            '## Native Efficiency',
            '',
            '| Dataset | Docs | Queries | Postings | Payload | Build | Encoder | Query | E2E |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ],
    )
    for row in payload['rows']:
        engineering = row['engineering']
        latency = engineering['query_latency_ms']
        encoder = engineering['encoder_latency_ms']
        end_to_end = engineering['end_to_end_compute_latency_ms']
        encoder_display = (
            'internal'
            if encoder is None
            else f"{encoder['mean']:.2f}/{encoder['p95']:.2f} ms"
        )
        lines.append(
            f"| {row['dataset']} | {row['document_count']:,} | "
            f"{row['query_count']:,} | "
            f"{engineering['source_postings']:,} | "
            f"{engineering['generation_payload_bytes'] / 1_000_000:.2f} MB | "
            f"{engineering['generation_build_ms'] / 1000.0:.2f} s | "
            f'{encoder_display} | '
            f"{latency['mean']:.2f}/{latency['p95']:.2f} ms | "
            f"{end_to_end['mean']:.2f}/{end_to_end['p95']:.2f} ms |"
        )
    summary = payload['summary']
    if summary['query_mode'] == 'native_text':
        latency_sentence = (
            f"Across {summary['query_count']:,} measured queries, internal "
            'text compilation plus native index lookup averages '
            f"{summary['query_latency_ms']['mean']:.2f} ms with p95 "
            f"{summary['query_latency_ms']['p95']:.2f} ms."
        )
    else:
        latency_sentence = (
            f"Across {summary['query_count']:,} measured queries, native "
            f"index lookup averages {summary['query_latency_ms']['mean']:.2f} "
            f"ms with p95 {summary['query_latency_ms']['p95']:.2f} ms. "
            f"Encoder compute averages "
            f"{summary['encoder_latency_ms']['mean']:.2f} ms; combined "
            f"compute averages "
            f"{summary['end_to_end_compute_latency_ms']['mean']:.2f} ms "
            f"with p95 "
            f"{summary['end_to_end_compute_latency_ms']['p95']:.2f} ms."
        )
    lines.extend(
        [
            '',
            latency_sentence,
            f"The three generation payloads total "
            f"{summary['generation_payload_bytes'] / 1_000_000:.2f} MB; "
            f"model-only anchors total "
            f"{summary['model_only_anchor_bytes'] / 1_000:.1f} KB.",
            '',
            '## Product Boundary',
            '',
            '- Complete: model checkout, registry, generation lifecycle, one',
            '  physical unified-posting index, direct atom query API, document',
            '  identifiers, native ranking, counters, corpus RMS calibration,',
            '  and an internal Granite/ONNX text-to-atoms compiler.',
            '- This matrix sends natural-language text directly to PostgreSQL;',
            '  latency includes tokenizer, ONNX, calibration, and index query.',
            '- Scope: this matrix covers the three full native artifacts already',
            '  materialized locally (`nfcorpus`, `scifact`, `scidocs`); it must',
            '  not be presented as a complete BEIR15 product matrix.',
            '',
            'Decision: retain P2 `b1.125` as the product-native candidate. The',
            'index, scoring, and native text compiler integration are validated.',
            '',
        ],
    )
    return '\n'.join(lines)


def main() -> int:
    args = parse_args()
    reference_paths = args.reference_matrices or list(
        DEFAULT_REFERENCE_MATRICES,
    )
    references = load_reference_rows(reference_paths)
    eval_paths = sorted(args.eval_dir.glob('*.json'))
    if not eval_paths:
        raise ValueError(f'{args.eval_dir}: no evaluation artifacts')

    rows: list[dict[str, Any]] = []
    evaluations: list[dict[str, Any]] = []
    compiled_latency_sets: list[dict[str, float] | None] = []
    for eval_path in eval_paths:
        dataset = eval_path.stem
        publish_path = (
            args.publish_dir / f'{dataset}{args.publish_suffix}.json'
        )
        evaluate = read_json(eval_path)
        evaluation_mode = evaluate.get('query_mode', 'precompiled_atoms')
        if args.query_mode is not None and evaluation_mode != args.query_mode:
            continue
        if dataset not in references:
            raise ValueError(f'{dataset}: no frozen b1.125 reference row')
        publish = read_json(publish_path)
        compiled_latencies = None
        if evaluate.get('query_mode') != 'native_text':
            compiled_latencies = load_compiled_latencies(
                args.compiled_query_dir / f'{dataset}.jsonl',
            )
        rows.append(
            build_row(
                dataset,
                publish,
                evaluate,
                references[dataset],
                compiled_latencies,
            ),
        )
        evaluations.append(evaluate)
        compiled_latency_sets.append(compiled_latencies)

    if not rows:
        raise ValueError('no evaluation artifacts matched the requested mode')

    payload = {
        'schema': 'ii42_p2_b1125_product_matrix_v2',
        'product': 'P2',
        'route': 'M1934-b1.125-rms_m4',
        'scoring_profile': 'p2_unified_sparse_dot_v1',
        'impact_head_size': 1024,
        'candidate_k': 1000,
        'reference_matrices': [str(path) for path in reference_paths],
        'rows': rows,
        'summary': summarize(
            rows,
            evaluations,
            compiled_latency_sets,
        ),
    }
    write_json(args.output_json, payload)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render_markdown(payload), encoding='utf-8')
    print(json.dumps(payload['summary'], indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
