#!/usr/bin/env python3
"""Summarize the strict 15-row native BM25, dense, and P2.1 matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any


DATASETS = (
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
METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
)
METHODS = ('bm25', 'dense', 'p2.1')
DENSE_REUSE_CANARIES = ('arguana', 'climate-fever')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', required=True, type=Path)
    parser.add_argument('--legacy-dense-dir', type=Path)
    parser.add_argument('--p2-dir', required=True, type=Path)
    parser.add_argument('--publish-dir', required=True, type=Path)
    parser.add_argument('--output-json', required=True, type=Path)
    parser.add_argument('--output-md', required=True, type=Path)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'{path}: expected an object')
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def query_digest(query_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for query_id in query_ids:
        digest.update(query_id.encode('utf-8'))
        digest.update(b'\0')
    return digest.hexdigest()


def load_baseline(
    path: Path,
    *,
    dataset: str,
    require_current_contract: bool,
    source: str,
) -> tuple[dict[str, float], list[str], dict[str, Any]]:
    payload = read_json(path)
    if payload.get('dataset') != dataset:
        raise ValueError(f'{path}: dataset mismatch')
    if int(payload.get('k', 0)) != 1000:
        raise ValueError(f'{path}: baseline depth is not 1000')
    if require_current_contract:
        if int(payload.get('workers', -1)) != 1:
            raise ValueError(
                f'{path}: concurrent baseline is not reproducible',
            )
        if int(payload.get('prepare_threshold', -1)) != 0:
            raise ValueError(
                f'{path}: unexpected psycopg prepare threshold',
            )
    rows = [row for row in payload['rows'] if row.get('source') == source]
    if len(rows) != 1:
        raise ValueError(f'{path}: expected one {source} row')
    row = rows[0]
    query_ids = [str(item['query_id']) for item in row['query_rows']]
    if query_ids != sorted(query_ids) or len(query_ids) != len(set(query_ids)):
        raise ValueError(f'{path}: baseline query ids are invalid')
    metrics = {key: float(row['summary'][key]) for key in METRICS}
    return metrics, query_ids, payload


def source_row(payload: dict[str, Any], source: str) -> dict[str, Any]:
    rows = [row for row in payload['rows'] if row.get('source') == source]
    if len(rows) != 1:
        raise ValueError(f'expected one {source} baseline row')
    return rows[0]


def verify_legacy_dense_reuse(
    *,
    baseline_dir: Path,
    legacy_dense_dir: Path,
) -> dict[str, Any]:
    canaries: list[dict[str, Any]] = []
    for dataset in DENSE_REUSE_CANARIES:
        current_path = baseline_dir / f'{dataset}.dense.json'
        legacy_path = legacy_dense_dir / dataset / 'baselines.json'
        _current_metrics, current_ids, current = load_baseline(
            current_path,
            dataset=dataset,
            require_current_contract=True,
            source='dense',
        )
        _legacy_metrics, legacy_ids, legacy = load_baseline(
            legacy_path,
            dataset=dataset,
            require_current_contract=False,
            source='dense',
        )
        current_row = source_row(current, 'dense')
        legacy_row = source_row(legacy, 'dense')
        if current_ids != legacy_ids:
            raise ValueError(f'{dataset}: dense reuse query ids differ')
        if current_row['query_rows'] != legacy_row['query_rows']:
            raise ValueError(
                f'{dataset}: dense reuse per-query metrics differ',
            )
        if current_row['summary'] != legacy_row['summary']:
            raise ValueError(f'{dataset}: dense reuse summary differs')
        canaries.append({
            'current_path': str(current_path),
            'current_sha256': sha256_file(current_path),
            'dataset': dataset,
            'legacy_path': str(legacy_path),
            'legacy_sha256': sha256_file(legacy_path),
            'query_count': len(current_ids),
            'status': 'exact_per_query_metric_match',
        })
    return {
        'canaries': canaries,
        'contract': (
            'legacy serial native VectorChord rows may be reused only after '
            'both current full-query canaries match exactly'
        ),
    }


def load_p2(
    path: Path,
    publish_path: Path,
    *,
    dataset: str,
) -> tuple[dict[str, float], list[str], dict[str, Any]]:
    payload = read_json(path)
    publication = read_json(publish_path)
    if payload.get('dataset') != dataset:
        raise ValueError(f'{path}: dataset mismatch')
    if payload.get('product') != 'P2.1':
        raise ValueError(f'{path}: not a P2.1 evaluation')
    if payload.get('query_mode') != 'native_text_sharded_generation':
        raise ValueError(f'{path}: P2.1 did not use native text queries')
    if int(payload.get('candidate_k', 0)) != 1000:
        raise ValueError(f'{path}: P2.1 depth is not 1000')
    if publication.get('published') is not True:
        raise ValueError(f'{publish_path}: P2.1 is not published')
    if len(publication['generations']) != int(
        publication['source_partitions'],
    ):
        raise ValueError(f'{publish_path}: P2.1 publication is partial')
    if publication.get('generation_table_tablespace') != (
        'ii42_m603_betty'
    ):
        raise ValueError(f'{publish_path}: P2.1 is not stored on Betty')
    for generation in publication['generations']:
        metadata = generation.get('metadata', {})
        if metadata.get('model_id') != publication.get('model_id'):
            raise ValueError(
                f'{publish_path}: generation model metadata mismatch',
            )
        if metadata.get('scoring_profile') != (
            'p2_unified_sparse_dot_v1'
        ):
            raise ValueError(
                f'{publish_path}: generation scoring metadata mismatch',
            )
    query_ids = [str(item['query_id']) for item in payload['per_query']]
    if query_ids != sorted(query_ids) or len(query_ids) != len(set(query_ids)):
        raise ValueError(f'{path}: P2.1 query ids are invalid')
    if query_digest(query_ids) != payload['summary']['query_ids_sha256']:
        raise ValueError(f'{path}: P2.1 query digest mismatch')
    metrics = {key: float(payload['summary'][key]) for key in METRICS}
    engineering = {
        'generation_count': int(payload['generation_count']),
        'generation_payload_bytes': int(
            publication['generation_payload_bytes'],
        ),
        'generation_stored_bytes': int(
            publication['generation_stored_bytes'],
        ),
        'query_latency_ms': payload['summary']['query_latency_ms'],
    }
    return metrics, query_ids, engineering


def macro(rows: list[dict[str, Any]], method: str) -> dict[str, float]:
    return {
        metric: statistics.fmean(
            float(row['methods'][method][metric]) for row in rows
        )
        for metric in METRICS
    }


def delta(
    left: dict[str, float],
    right: dict[str, float],
) -> dict[str, float]:
    return {metric: left[metric] - right[metric] for metric in METRICS}


def render_markdown(payload: dict[str, Any]) -> str:
    labels = {
        'bm25': 'BM25s native',
        'dense': 'VectorChord dense',
        'p2.1': 'II42 P2.1',
    }
    lines = [
        '# II42 P2.1 Full Native BEIR15 Recall Matrix',
        '',
        'All rows use the local PostgreSQL product path and candidate depth '
        '`k=1000`. BM25 and P2.1 use native inverted-index traversal; dense '
        'uses the native VectorChord index. P2.1 compiles raw query text '
        'inside PostgreSQL and queries one logical unified-posting index.',
        '',
        '## Macro Matrix',
        '',
        '| Method | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB@1000 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for method in METHODS:
        row = payload['macro'][method]
        lines.append(
            f"| {labels[method]} | {row['ndcg_at_10']:.6f} | "
            f"{row['map_at_100']:.6f} | {row['recall_at_100']:.6f} | "
            f"{row['mrr_at_20']:.6f} | "
            f"{row['candidate_upper_bound']:.6f} |"
        )
    p2_bm25 = payload['deltas']['p2.1_minus_bm25']
    p2_dense = payload['deltas']['p2.1_minus_dense']
    p2_recall_wins_bm25 = sum(
        row['deltas']['p2.1_minus_bm25']['recall_at_100'] > 0.0
        for row in payload['datasets']
    )
    p2_recall_wins_dense = sum(
        row['deltas']['p2.1_minus_dense']['recall_at_100'] > 0.0
        for row in payload['datasets']
    )
    p2_cub_wins_dense = sum(
        row['deltas']['p2.1_minus_dense'][
            'candidate_upper_bound'
        ] > 0.0
        for row in payload['datasets']
    )
    dense_recall_regressions = sorted(
        (
            (
                row['dataset'],
                row['deltas']['p2.1_minus_dense']['recall_at_100'],
            )
            for row in payload['datasets']
            if row['deltas']['p2.1_minus_dense']['recall_at_100'] < 0.0
        ),
        key=lambda item: item[1],
    )
    regression_text = ', '.join(
        f'`{dataset}` {value:+.6f}'
        for dataset, value in dense_recall_regressions
    )
    lines.extend([
        '',
        '## Decision Summary',
        '',
        '- P2.1 minus BM25s macro: '
        f"NDCG@10 `{p2_bm25['ndcg_at_10']:+.6f}`, "
        f"MAP@100 `{p2_bm25['map_at_100']:+.6f}`, "
        f"Recall@100 `{p2_bm25['recall_at_100']:+.6f}`, "
        f"MRR@20 `{p2_bm25['mrr_at_20']:+.6f}`, "
        f"CUB@1000 `{p2_bm25['candidate_upper_bound']:+.6f}`.",
        '- P2.1 minus VectorChord macro: '
        f"NDCG@10 `{p2_dense['ndcg_at_10']:+.6f}`, "
        f"MAP@100 `{p2_dense['map_at_100']:+.6f}`, "
        f"Recall@100 `{p2_dense['recall_at_100']:+.6f}`, "
        f"MRR@20 `{p2_dense['mrr_at_20']:+.6f}`, "
        f"CUB@1000 `{p2_dense['candidate_upper_bound']:+.6f}`.",
        f'- P2.1 wins Recall@100 on `{p2_recall_wins_bm25}/15` rows '
        f'against BM25s and `{p2_recall_wins_dense}/15` rows against '
        f'VectorChord. It wins CUB@1000 on `{p2_cub_wins_dense}/15` '
        'rows against VectorChord.',
        f'- Dense-relative Recall@100 regressions: {regression_text}.',
        '',
        'P2.1 validates the unified-posting product shape as a strong '
        'candidate generator: it nearly matches dense macro Recall@100 '
        'while increasing candidate upper bound. It does not replace dense '
        'head ranking at this checkpoint because NDCG@10, MAP@100, and '
        'MRR@20 remain lower. The next bottleneck is score calibration and '
        'boundary ordering, not broader candidate expansion.',
    ])
    lines.extend([
        '',
        '## Per-Dataset Recall@100',
        '',
        '| Dataset | BM25s | VectorChord | P2.1 | P2.1-BM25s | '
        'P2.1-Dense |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['datasets']:
        methods = row['methods']
        lines.append(
            f"| {row['dataset']} | "
            f"{methods['bm25']['recall_at_100']:.6f} | "
            f"{methods['dense']['recall_at_100']:.6f} | "
            f"{methods['p2.1']['recall_at_100']:.6f} | "
            f"{row['deltas']['p2.1_minus_bm25']['recall_at_100']:+.6f} | "
            f"{row['deltas']['p2.1_minus_dense']['recall_at_100']:+.6f} |"
        )
    for metric, title in (
        ('ndcg_at_10', 'NDCG@10'),
        ('map_at_100', 'MAP@100'),
        ('mrr_at_20', 'MRR@20'),
        ('candidate_upper_bound', 'Candidate Upper Bound@1000'),
    ):
        lines.extend([
            '',
            f'## Per-Dataset {title}',
            '',
            f'| Dataset | BM25s | VectorChord | P2.1 |',
            '| --- | ---: | ---: | ---: |',
        ])
        for row in payload['datasets']:
            methods = row['methods']
            lines.append(
                f"| {row['dataset']} | {methods['bm25'][metric]:.6f} | "
                f"{methods['dense'][metric]:.6f} | "
                f"{methods['p2.1'][metric]:.6f} |"
            )
    engineering = payload['engineering']
    lines.extend([
        '',
        '## P2.1 Engineering Summary',
        '',
        f"- Generation shards: `{engineering['generation_count']}`",
        f"- Logical payload bytes: "
        f"`{engineering['generation_payload_bytes']}`",
        f"- Stored generation bytes: "
        f"`{engineering['generation_stored_bytes']}`",
        f"- Query latency mean across dataset means: "
        f"`{engineering['query_latency_ms_mean']:.3f} ms`",
        f"- Query latency p95 across dataset p95 values: "
        f"`{engineering['query_latency_ms_p95_mean']:.3f} ms`",
        '',
        'The VectorChord matrix is intentionally single-worker. Concurrent '
        'approximate queries produced schedule-dependent results during the '
        'reproducibility audit, so concurrent output was rejected.',
    ])
    if payload['provenance']['dense_reuse'] is not None:
        canaries = payload['provenance']['dense_reuse']['canaries']
        lines.extend([
            '',
            'The retained serial VectorChord matrix was reused after exact '
            'full-query per-query metric matches on `ArguAna` and '
            '`Climate-FEVER` in this run. The audit paths and SHA-256 values '
            'are recorded in the JSON artifact.',
            f"Reuse canary queries: `{sum(row['query_count'] for row in canaries)}`.",
        ])
    return '\n'.join(lines) + '\n'


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    baseline_elapsed = {'bm25': 0.0, 'dense': 0.0}
    dense_reuse = None
    if args.legacy_dense_dir is not None:
        dense_reuse = verify_legacy_dense_reuse(
            baseline_dir=args.baseline_dir,
            legacy_dense_dir=args.legacy_dense_dir,
        )
    for dataset in DATASETS:
        bm25, bm25_ids, bm25_payload = load_baseline(
            args.baseline_dir / f'{dataset}.bm25.json',
            dataset=dataset,
            require_current_contract=True,
            source='bm25',
        )
        dense_path = args.baseline_dir / f'{dataset}.dense.json'
        dense_current = dense_path.is_file()
        if not dense_current:
            if args.legacy_dense_dir is None:
                raise FileNotFoundError(dense_path)
            dense_path = (
                args.legacy_dense_dir / dataset / 'baselines.json'
            )
        dense, dense_ids, dense_payload = load_baseline(
            dense_path,
            dataset=dataset,
            require_current_contract=dense_current,
            source='dense',
        )
        p2, p2_ids, engineering = load_p2(
            args.p2_dir / f'{dataset}.json',
            args.publish_dir / f'{dataset}.json',
            dataset=dataset,
        )
        if bm25_ids != dense_ids or bm25_ids != p2_ids:
            raise ValueError(f'{dataset}: method query ids differ')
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
                'bm25_path': str(
                    args.baseline_dir / f'{dataset}.bm25.json'
                ),
                'dense_path': str(dense_path),
                'dense_reused': not dense_current,
                'p2_path': str(args.p2_dir / f'{dataset}.json'),
            },
            'query_count': len(p2_ids),
            'query_ids_sha256': query_digest(p2_ids),
        })
    macros = {method: macro(rows, method) for method in METHODS}
    payload = {
        'candidate_k': 1000,
        'dataset_count': len(rows),
        'datasets': rows,
        'deltas': {
            'p2.1_minus_bm25': delta(macros['p2.1'], macros['bm25']),
            'p2.1_minus_dense': delta(macros['p2.1'], macros['dense']),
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
            'dense_reuse': dense_reuse,
        },
        'query_count': sum(row['query_count'] for row in rows),
        'schema': 'ii42_p2_1_full_native_beir15_matrix_v1',
    }
    return payload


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
