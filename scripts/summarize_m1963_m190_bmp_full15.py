#!/usr/bin/env python3
"""Compile exact-BMP M1963 rows into the native BEIR15 matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA = 'm1963_m190_bmp_full15_matrix_v1'
ROW_SCHEMA = 'm1963_m190_bmp_quality_v1'
CHECKPOINT_SHA256 = (
    '49dfd1e8de9cbbe270c1f98793157101f1892cf3dd32d10033ead66d47e2360b'
)
EXPECTED_DATASETS = (
    'arguana',
    'climate-fever',
    'cqadupstack',
    'dbpedia-entity',
    'fever',
    'fiqa',
    'hotpotqa',
    'msmarco',
    'nfcorpus',
    'nq',
    'quora',
    'scidocs',
    'scifact',
    'trec-covid',
    'webis-touche2020',
)
METHODS = ('bm25', 'dense', 'p2.1', 'm190_raw_bmp')
METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
)
PRINCIPAL_METRICS = METRICS[:4]
MIN_DENSE_RETENTION = 0.90
MATERIAL_MAP_LOSS = -0.03
MSMARCO_VALIDATION_SCHEMA = (
    'm1960_historical_embedding_artifact_verification_v1'
)
MSMARCO_ARTIFACT_CLASS = 'betty_recovered_historical_m150_pplx'
MSMARCO_DOCUMENTS_SHA256 = (
    'fa6e515b03add6cff23d3e4f19c91b7061f5b805dfeefaabbad94057dca9c4ba'
)
MSMARCO_QUERIES_SHA256 = (
    'b95b63fe5824909712ce6aa8d3417849db5cd2d714a41200d25eb8290b030555'
)
MSMARCO_QRELS_SHA256 = (
    'f1d6165470bf61df7f0aecc6664bfc521509aa61edf42079b8cbfebf46279512'
)
MSMARCO_REQUIRED_CHECKS = (
    'document_anchors_valid',
    'document_rows_valid',
    'document_samples_valid',
    'documents_are_physical',
    'embedding_dimensions_valid',
    'prepare_summary_valid',
    'qrel_documents_valid',
    'query_qrel_identity_valid',
)
VALID_ROW_DECISIONS = {
    'accept_dataset_native_raw_m190',
    'retain_quality_diagnose_engine_cost',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--run-root',
        type=Path,
        default=Path('/Volumes/Betty/II42/m1963-m190-bmp-full15-v1'),
    )
    parser.add_argument(
        '--surface-root',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1/surfaces'
        ),
    )
    parser.add_argument(
        '--baseline-matrix',
        type=Path,
        default=Path(
            'runs/ii42-p2-beir15-native-full-v1/'
            'ii42_p2_1_beir15_native_full_matrix.json'
        ),
    )
    parser.add_argument(
        '--msmarco-validation',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1/provenance/'
            'msmarco_historical_embedding_validation.json'
        ),
    )
    parser.add_argument('--datasets', default=','.join(EXPECTED_DATASETS))
    parser.add_argument(
        '--output-json',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/m1963-m190-bmp-full15-v1/'
            'm1963_full15_matrix.json'
        ),
    )
    parser.add_argument(
        '--output-report',
        type=Path,
        default=Path(
            'docs/research-reports/m1900-m1999/'
            'ii42-m1963-m190-bmp-full15-report.md'
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'expected JSON object: {path}')
    return payload


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if len(values) != len(set(values)):
        raise ValueError(f'query IDs are not unique: {path}')
    return values


def load_msmarco_provenance(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    if payload.get('schema') != MSMARCO_VALIDATION_SCHEMA:
        raise ValueError('invalid recovered MSMARCO validation schema')
    if payload.get('dataset') != 'msmarco':
        raise ValueError('invalid recovered MSMARCO validation dataset')
    if payload.get('decision') != 'accept_recovered_historical_artifact':
        raise ValueError('recovered MSMARCO artifact was not accepted')
    checks = payload.get('checks')
    if not isinstance(checks, Mapping):
        raise ValueError('recovered MSMARCO validation checks are missing')
    if set(checks) != set(MSMARCO_REQUIRED_CHECKS):
        raise ValueError('recovered MSMARCO validation checks differ')
    if not all(bool(checks[key]) for key in MSMARCO_REQUIRED_CHECKS):
        raise ValueError('recovered MSMARCO validation checks failed')

    provenance = payload.get('provenance', {})
    if provenance.get('artifact_class') != MSMARCO_ARTIFACT_CLASS:
        raise ValueError('recovered MSMARCO artifact class mismatch')
    if provenance.get('cross_hardware_rematerialization') is not False:
        raise ValueError('MSMARCO must not use cross-hardware rematerialization')
    if provenance.get('postgres_halfvec_export') is not False:
        raise ValueError('MSMARCO must not use PostgreSQL halfvec export')
    if payload['documents'].get('rows') != 8_841_823:
        raise ValueError('recovered MSMARCO document row count mismatch')
    if payload['documents'].get('sha256') != MSMARCO_DOCUMENTS_SHA256:
        raise ValueError('recovered MSMARCO document digest mismatch')
    if payload['queries'].get('sha256') != MSMARCO_QUERIES_SHA256:
        raise ValueError('recovered MSMARCO query digest mismatch')
    qrels_sha256 = payload['qrels']['signature'].get('sha256')
    if qrels_sha256 != MSMARCO_QRELS_SHA256:
        raise ValueError('recovered MSMARCO qrels digest mismatch')

    return {
        'artifact_class': MSMARCO_ARTIFACT_CLASS,
        'cross_hardware_rematerialization': False,
        'postgres_halfvec_export': False,
        'documents_sha256': MSMARCO_DOCUMENTS_SHA256,
        'document_rows': 8_841_823,
        'queries_sha256': MSMARCO_QUERIES_SHA256,
        'qrels_sha256': MSMARCO_QRELS_SHA256,
        'validation': {
            'path': str(path.resolve()),
            'size': path.stat().st_size,
            'sha256': file_sha256(path),
        },
    }


def query_ids_digest(query_ids: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for query_id in sorted(query_ids):
        digest.update(query_id.encode('utf-8'))
        digest.update(b'\0')
    return digest.hexdigest()


def mean(values: Iterable[float]) -> float:
    rows = list(values)
    if not rows:
        raise ValueError('cannot average an empty metric')
    return sum(rows) / len(rows)


def pearson_correlation(
    left: Sequence[float],
    right: Sequence[float],
) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError('Pearson inputs must have equal length >= 2')
    left_mean = mean(left)
    right_mean = mean(right)
    covariance = sum(
        (x - left_mean) * (y - right_mean)
        for x, y in zip(left, right, strict=True)
    )
    left_variance = sum((x - left_mean) ** 2 for x in left)
    right_variance = sum((y - right_mean) ** 2 for y in right)
    denominator = math.sqrt(left_variance * right_variance)
    if denominator == 0.0:
        return None
    return covariance / denominator


def quality_attribution(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    cub_deltas = [
        float(row['deltas']['m190_minus_p2.1']['candidate_upper_bound'])
        for row in rows
    ]
    correlations = {
        metric: pearson_correlation(
            cub_deltas,
            [
                float(row['deltas']['m190_minus_p2.1'][metric])
                for row in rows
            ],
        )
        for metric in PRINCIPAL_METRICS
    }
    material_rows = [
        str(row['dataset'])
        for row in rows
        if float(row['deltas']['m190_minus_p2.1']['map_at_100'])
        < MATERIAL_MAP_LOSS
    ]
    lower_cub_rows = [
        str(row['dataset'])
        for row in rows
        if (
            str(row['dataset']) in material_rows
            and float(
                row['deltas']['m190_minus_p2.1']['candidate_upper_bound']
            )
            < 0.0
        )
    ]
    return {
        'material_map_loss_threshold': MATERIAL_MAP_LOSS,
        'material_map_loss_rows': material_rows,
        'material_map_loss_row_count': len(material_rows),
        'material_map_loss_rows_with_lower_cub': lower_cub_rows,
        'material_map_loss_rows_with_lower_cub_count': len(lower_cub_rows),
        'pearson_cub_delta_vs_principal_delta': correlations,
    }


def metric_delta(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> dict[str, float]:
    return {
        metric: float(left[metric]) - float(right[metric])
        for metric in METRICS
    }


def metric_macro(
    rows: Sequence[Mapping[str, Any]],
    method: str,
) -> dict[str, float]:
    return {
        metric: mean(
            float(row['methods'][method][metric])
            for row in rows
        )
        for metric in METRICS
    }


def parse_datasets(value: str) -> tuple[str, ...]:
    datasets = tuple(item.strip() for item in value.split(',') if item.strip())
    if not datasets or len(datasets) != len(set(datasets)):
        raise ValueError('--datasets must contain unique dataset names')
    unknown = set(datasets) - set(EXPECTED_DATASETS)
    if unknown:
        raise ValueError(f'unknown datasets: {sorted(unknown)}')
    return datasets


def all_engine_gates_pass(payload: Mapping[str, Any]) -> bool:
    gate = payload['gate']
    return all(
        bool(gate[key])
        for key in (
            'exactness_pass',
            'sample_recall_retention_pass',
            'bmp_p95_pass',
            'bytes_per_document_pass',
            'finite_cost_pass',
        )
    )


def quality_gates_pass(payload: Mapping[str, Any]) -> bool:
    gate = payload['gate']
    return bool(
        gate['exactness_pass']
        and gate['sample_recall_retention_pass']
    )


def quality_matrix_decision(
    *,
    complete: bool,
    recall_retention: float,
    map_retention: float,
    principal_wins_vs_p2: int,
) -> str:
    if not complete:
        return 'await_full15'
    if (
        recall_retention < MIN_DENSE_RETENTION
        or map_retention < MIN_DENSE_RETENTION
    ):
        return 'reject_m190_quality_fallback'
    if principal_wins_vs_p2 == 0:
        return 'retain_as_training_evidence_stop_optimization'
    return 'retain_m190_self_trained_fallback'


def product_matrix_decision(
    *,
    complete: bool,
    engine_pass: bool,
    quality_decision: str,
) -> str:
    if not complete:
        return 'await_full15'
    if quality_decision != 'retain_m190_self_trained_fallback':
        return quality_decision
    if not engine_pass:
        return 'hold_repair_native_engine_cost'
    return quality_decision


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    datasets = parse_datasets(args.datasets)
    baseline = load_json(args.baseline_matrix)
    msmarco_provenance = load_msmarco_provenance(
        args.msmarco_validation
    )
    baseline_rows = {
        str(row['dataset']): row
        for row in baseline['datasets']
    }
    if set(baseline_rows) != set(EXPECTED_DATASETS):
        raise ValueError('baseline matrix is not the frozen BEIR15 surface')

    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        baseline_row = baseline_rows[dataset]
        result_path = args.run_root / dataset / 'summary.json'
        result = load_json(result_path)
        if result.get('schema') != ROW_SCHEMA:
            raise ValueError(f'{dataset}: invalid M1963 row schema')
        if result.get('dataset') != dataset:
            raise ValueError(f'{dataset}: result dataset mismatch')
        if result.get('checkpoint_sha256') != CHECKPOINT_SHA256:
            raise ValueError(f'{dataset}: checkpoint digest mismatch')
        if result.get('quality_surface') != (
            'all_queries_official_bmp_top1000'
        ):
            raise ValueError(f'{dataset}: invalid quality surface')
        if result.get('qrels_usage') != 'evaluation_only':
            raise ValueError(f'{dataset}: qrels usage mismatch')
        if result.get('decision') not in VALID_ROW_DECISIONS:
            raise ValueError(f'{dataset}: row quality surface is invalid')
        if not quality_gates_pass(result):
            raise ValueError(f'{dataset}: exactness/quantization gate failed')

        query_ids_path = (
            args.surface_root / dataset / f'{dataset}.query_ids.txt'
        )
        expected_file_digest = result['inputs']['query_ids']['sha256']
        if file_sha256(query_ids_path) != expected_file_digest:
            raise ValueError(f'{dataset}: query ID file signature mismatch')
        query_ids = read_ids(query_ids_path)
        query_digest = query_ids_digest(query_ids)
        if query_digest != baseline_row['query_ids_sha256']:
            raise ValueError(f'{dataset}: baseline query identities differ')
        if len(query_ids) != int(result['surface']['queries']):
            raise ValueError(f'{dataset}: query count mismatch')
        embedded_digest = result['surface'].get('query_ids_sha256')
        if embedded_digest is not None and embedded_digest != query_digest:
            raise ValueError(f'{dataset}: embedded query digest mismatch')

        raw = result['quality']['official_bmp']
        methods = {
            'bm25': baseline_row['methods']['bm25'],
            'dense': baseline_row['methods']['dense'],
            'p2.1': baseline_row['methods']['p2.1'],
            'm190_raw_bmp': {metric: float(raw[metric]) for metric in METRICS},
        }
        rows.append(
            {
                'dataset': dataset,
                'query_count': len(query_ids),
                'query_ids_sha256': query_digest,
                'methods': methods,
                'deltas': {
                    'm190_minus_bm25': metric_delta(raw, methods['bm25']),
                    'm190_minus_dense': metric_delta(raw, methods['dense']),
                    'm190_minus_p2.1': metric_delta(raw, methods['p2.1']),
                },
                'engineering': {
                    'engine_gate_pass': all_engine_gates_pass(result),
                    'documents': int(result['surface']['documents']),
                    'document_nonzeros': int(
                        result['surface']['document_nonzeros']
                    ),
                    'index_bytes': int(result['index']['bytes']),
                    'index_bytes_per_document': float(
                        result['index']['bytes_per_document']
                    ),
                    'peak_rss_gib': max(
                        int(result['index']['peak_rss_bytes']),
                        int(
                            result['index'][
                                'peak_rss_bytes_after_queries'
                            ]
                        ),
                    )
                    / (1024.0 ** 3),
                    'build_seconds': float(result['index']['build_seconds']),
                    'load_seconds': float(result['index']['load_seconds']),
                    'p50_ms': float(result['latency']['p50_ms']),
                    'p95_ms': float(result['latency']['p95_ms']),
                    'sample_recall_retention': float(
                        result['gate']['sample_recall_retention']
                    ),
                    'strict_boundary_match_ratio': float(
                        result['exactness']['strict_boundary_match_ratio']
                    ),
                },
            }
        )

    macro = {
        method: metric_macro(rows, method)
        for method in METHODS
    }
    raw_macro = macro['m190_raw_bmp']
    dense_macro = macro['dense']
    p2_macro = macro['p2.1']
    recall_retention = (
        raw_macro['recall_at_100'] / dense_macro['recall_at_100']
    )
    map_retention = raw_macro['map_at_100'] / dense_macro['map_at_100']
    principal_wins = sum(
        raw_macro[metric] > p2_macro[metric]
        for metric in PRINCIPAL_METRICS
    )
    complete = set(datasets) == set(EXPECTED_DATASETS)
    engine_pass = all(
        bool(row['engineering']['engine_gate_pass'])
        for row in rows
    )
    quality_decision = quality_matrix_decision(
        complete=complete,
        recall_retention=recall_retention,
        map_retention=map_retention,
        principal_wins_vs_p2=principal_wins,
    )
    decision = product_matrix_decision(
        complete=complete,
        engine_pass=engine_pass,
        quality_decision=quality_decision,
    )
    return {
        'schema': SCHEMA,
        'decision': decision,
        'quality_decision': quality_decision,
        'checkpoint_sha256': CHECKPOINT_SHA256,
        'provenance': {
            'msmarco_embedding_artifact': msmarco_provenance,
        },
        'dataset_count': len(rows),
        'expected_dataset_count': len(EXPECTED_DATASETS),
        'query_count': sum(row['query_count'] for row in rows),
        'datasets': rows,
        'macro': macro,
        'quality_attribution': quality_attribution(rows),
        'gate': {
            'complete_full15': complete,
            'all_engine_gates_pass': engine_pass,
            'dense_recall_retention': recall_retention,
            'dense_recall_retention_pass': (
                recall_retention >= MIN_DENSE_RETENTION
            ),
            'dense_map_retention': map_retention,
            'dense_map_retention_pass': (
                map_retention >= MIN_DENSE_RETENTION
            ),
            'principal_macro_wins_vs_p2.1': principal_wins,
        },
        'validation_scope': (
            'heldout_query_and_label_seen_corpus_exact_bmp'
        ),
    }


def comparison_table(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
) -> list[str]:
    if metric not in METRICS:
        raise ValueError(f'unknown comparison metric: {metric}')
    lines = [
        '| Dataset | BM25 | PPLX Dense | P2.1 | Raw M190 Exact BMP |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        methods = row['methods']
        lines.append(
            f"| {row['dataset']} | {methods['bm25'][metric]:.6f} | "
            f"{methods['dense'][metric]:.6f} | "
            f"{methods['p2.1'][metric]:.6f} | "
            f"{methods['m190_raw_bmp'][metric]:.6f} |"
        )
    return lines


def render_report(payload: Mapping[str, Any]) -> str:
    gate = payload['gate']
    attribution = payload['quality_attribution']
    msmarco_provenance = payload['provenance'][
        'msmarco_embedding_artifact'
    ]
    labels = {
        'bm25': 'BM25',
        'dense': 'PPLX Dense',
        'p2.1': 'P2.1',
        'm190_raw_bmp': 'Raw M190 Exact BMP',
    }
    if payload['decision'] == 'reject_m190_quality_fallback':
        conclusion = [
            'The full15 quality surface rejects raw M190 as a deployable',
            'self-trained fallback. Dense Recall retention passes, but dense',
            'MAP retention misses its floor. The small NDCG/MRR gains over',
            'P2.1 do not offset the MAP and Recall losses. Freeze the audited',
            'checkpoint as training evidence and stop historical-route',
            'optimization; do not reopen scorer, DF-pruning, or checkpoint',
            'tuning on this route.',
        ]
    elif payload['decision'] == 'hold_repair_native_engine_cost':
        conclusion = [
            'The quality surface retains raw M190, but native engine gates',
            'still block product promotion. Repair only the engine cost path',
            'without changing the frozen representation or scorer.',
        ]
    elif payload['decision'] == 'retain_m190_self_trained_fallback':
        conclusion = [
            'Raw M190 passes the full15 quality and native engine gates and',
            'can be retained as the audited self-trained fallback.',
        ]
    else:
        conclusion = [
            'This matrix is incomplete and remains diagnostic only.',
        ]
    lines = [
        '# M1963 Raw M190 Exact-BMP Full15 Report',
        '',
        f"Decision: **{payload['decision']}**",
        '',
        f"Quality decision: **{payload['quality_decision']}**",
        '',
        '## Scope',
        '',
        f"- completed datasets: `{payload['dataset_count']}/15`;",
        f"- official queries: `{payload['query_count']}`;",
        '- representation: frozen raw M190 learned impacts;',
        '- execution: exact patched BMP, u8 postings and u32 accumulation;',
        '- no BM25 fusion, pruning, retraining, or dataset-specific tuning;',
        '- qrels are evaluation-only; corpora were visible during M190 training.',
        '- MSMARCO embeddings: Betty-recovered historical M150 PPLX artifact;',
        '- MSMARCO cross-hardware rematerialization: '
        f"`{msmarco_provenance['cross_hardware_rematerialization']}`;",
        '- MSMARCO PostgreSQL halfvec export: '
        f"`{msmarco_provenance['postgres_halfvec_export']}`;",
        '- MSMARCO document SHA-256: '
        f"`{msmarco_provenance['documents_sha256']}`.",
        '',
        '## Macro Matrix',
        '',
        '| Method | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB@1000 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for method in METHODS:
        values = payload['macro'][method]
        lines.append(
            f"| {labels[method]} | {values['ndcg_at_10']:.6f} | "
            f"{values['map_at_100']:.6f} | "
            f"{values['recall_at_100']:.6f} | "
            f"{values['mrr_at_20']:.6f} | "
            f"{values['candidate_upper_bound']:.6f} |"
        )
    lines.extend(
        [
            '',
            '## Per-Dataset Matrix',
            '',
            '### Recall@100',
            '',
            *comparison_table(payload['datasets'], 'recall_at_100'),
            '',
            '### MAP@100',
            '',
            *comparison_table(payload['datasets'], 'map_at_100'),
            '',
            '### NDCG@10',
            '',
            *comparison_table(payload['datasets'], 'ndcg_at_10'),
            '',
            '### MRR@20',
            '',
            *comparison_table(payload['datasets'], 'mrr_at_20'),
            '',
            '### Candidate Upper Bound@1000',
            '',
            *comparison_table(
                payload['datasets'],
                'candidate_upper_bound',
            ),
            '',
            '## Engine Rows',
            '',
            '| Dataset | Gate | Docs | Bytes/doc | Build s | Peak RSS GiB | '
            'p50 ms | p95 ms | '
            'Sample Recall retention | Exact boundary |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | '
            '---: | ---: |',
        ]
    )
    for row in payload['datasets']:
        values = row['engineering']
        lines.append(
            f"| {row['dataset']} | {values['engine_gate_pass']} | "
            f"{values['documents']} | "
            f"{values['index_bytes_per_document']:.1f} | "
            f"{values['build_seconds']:.3f} | "
            f"{values['peak_rss_gib']:.2f} | "
            f"{values['p50_ms']:.3f} | {values['p95_ms']:.3f} | "
            f"{values['sample_recall_retention']:.6f} | "
            f"{values['strict_boundary_match_ratio']:.6f} |"
        )
    correlations = attribution['pearson_cub_delta_vs_principal_delta']
    material_rows = ', '.join(attribution['material_map_loss_rows']) or 'none'
    lines.extend(
        [
            '',
            '## Quality Attribution',
            '',
            'Pearson correlations compare the M190-minus-P2.1 CUB delta with',
            'the corresponding principal-metric delta across dataset rows:',
            '',
            f"- Recall@100: `{correlations['recall_at_100']:.6f}`;",
            f"- MAP@100: `{correlations['map_at_100']:.6f}`;",
            f"- NDCG@10: `{correlations['ndcg_at_10']:.6f}`;",
            f"- MRR@20: `{correlations['mrr_at_20']:.6f}`.",
            '',
            f"Rows with MAP delta below `{MATERIAL_MAP_LOSS:.2f}`: "
            f"`{material_rows}`. "
            f"`{attribution['material_map_loss_rows_with_lower_cub_count']}`/"
            f"`{attribution['material_map_loss_row_count']}` also have lower "
            'CUB than P2.1.',
            '',
            'This is descriptive rather than causal evidence. A strong positive',
            'association and lower CUB on every material-loss row identify',
            'candidate coverage as the first bottleneck; they do not prove that',
            'ranking calibration is irrelevant on smaller-loss rows.',
        ]
    )
    lines.extend(
        [
            '',
            '## Gates',
            '',
            f"- full15 complete: `{gate['complete_full15']}`;",
            f"- all native engine gates pass: "
            f"`{gate['all_engine_gates_pass']}`;",
            f"- dense Recall retention: "
            f"`{gate['dense_recall_retention']:.6f}`;",
            f"- dense MAP retention: `{gate['dense_map_retention']:.6f}`;",
            f"- principal macro wins vs P2.1: "
            f"`{gate['principal_macro_wins_vs_p2.1']}/4`.",
            '',
            'Promotion requires all 15 signed rows, every engine gate, and',
            'both dense-retention floors.',
            'The fixed M190+BM25 broad9 hybrid remains a separate-candidate',
            'quality ceiling and is not represented as a single-index product.',
            '',
            '## Conclusion',
            '',
            *conclusion,
            '',
        ]
    )
    return '\n'.join(lines)


def main() -> None:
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


if __name__ == '__main__':
    main()
