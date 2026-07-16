#!/usr/bin/env python3
"""Evaluate frozen raw M190 impacts with exact BMP on a complete corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from audit_m1520_ursi_posting_surface import mean_fields, quality_metrics
from benchmark_m1660_official_bmp import (
    LOCKED_BLOCK_SIZE,
    LOCKED_CANDIDATE_K,
    LOCKED_TOP_K,
    audit_topk,
    bmp_query,
    build_index,
    file_signature,
    index_manifest,
    latency_summary,
    load_qrels,
    quantize_documents,
    quantize_query,
    read_ids,
    rss_bytes,
    summarize_audits,
)


SCHEMA = 'm1963_m190_bmp_quality_v1'
SOURCE_SCHEMA = 'm1960_m190_checkpoint_surface_v1'
EXPECTED_CHECKPOINT_SHA256 = (
    '49dfd1e8de9cbbe270c1f98793157101f1892cf3dd32d10033ead66d47e2360b'
)
MAX_P95_MS = 50.0
MAX_BYTES_PER_DOCUMENT = 2_000.0
MIN_SAMPLE_RECALL_RETENTION = 0.95


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--document-ids', type=Path, required=True)
    parser.add_argument('--query-ids', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--engine-patch', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--block-size', type=int, default=LOCKED_BLOCK_SIZE)
    parser.add_argument('--top-k', type=int, default=LOCKED_TOP_K)
    parser.add_argument(
        '--candidate-k',
        type=int,
        default=LOCKED_CANDIDATE_K,
    )
    parser.add_argument('--warmup-queries', type=int, default=5)
    parser.add_argument('--audit-sample-queries', type=int, default=16)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=1.0)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1963] {message}', flush=True)


def query_ids_digest(query_ids: Sequence[str]) -> str:
    """Match the canonical query-set identity used by product matrices."""
    digest = hashlib.sha256()
    for query_id in sorted(query_ids):
        digest.update(query_id.encode('utf-8'))
        digest.update(b'\0')
    return digest.hexdigest()


def exact_topk_indices(
    scores: np.ndarray,
    row_ids: Sequence[str],
    limit: int,
) -> np.ndarray:
    if scores.shape != (len(row_ids),):
        raise ValueError('score and row-id shapes differ')
    if limit <= 0:
        raise ValueError('limit must be positive')
    limit = min(limit, len(row_ids))
    if limit == len(row_ids):
        return np.lexsort((np.asarray(row_ids), -scores)).astype(
            np.int64,
            copy=False,
        )
    boundary = np.partition(scores, len(scores) - limit)[len(scores) - limit]
    strict = np.flatnonzero(scores > boundary)
    ties = np.flatnonzero(scores == boundary)
    remaining = limit - len(strict)
    if remaining < 0:
        raise RuntimeError('top-k boundary accounting failed')
    tie_ids = np.asarray(row_ids)[ties]
    selected_ties = ties[np.argsort(tie_ids, kind='stable')[:remaining]]
    selected = np.concatenate((strict, selected_ties))
    order = np.lexsort((np.asarray(row_ids)[selected], -scores[selected]))
    return selected[order].astype(np.int64, copy=False)


def deterministic_sample_offsets(row_count: int, sample_count: int) -> tuple[int, ...]:
    if row_count <= 0 or sample_count <= 0:
        raise ValueError('row and sample counts must be positive')
    count = min(row_count, sample_count)
    return tuple(
        int(value)
        for value in np.linspace(0, row_count - 1, count, dtype=np.int64)
    )


def validate_source_manifest(
    path: Path,
    *,
    dataset: str,
    documents: Path,
    queries: Path,
    document_ids: Path,
    query_ids: Path,
    qrels: Path,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != SOURCE_SCHEMA:
        raise ValueError('invalid M1960 source manifest schema')
    if payload.get('config', {}).get('dataset') != dataset:
        raise ValueError('M1960 source dataset mismatch')
    checkpoint = payload.get('checkpoint', {}).get('signature', {})
    if checkpoint.get('sha256') != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError('M190 checkpoint digest mismatch')
    expected_outputs = {
        str(row['name']): row
        for row in payload.get('outputs', [])
    }
    for candidate in (documents, queries, document_ids, query_ids):
        expected = expected_outputs.get(candidate.name)
        if expected is None:
            raise ValueError(f'M1960 manifest output missing: {candidate.name}')
        actual = file_signature(candidate)
        if actual['size'] != expected['size']:
            raise ValueError(f'M1960 output size mismatch: {candidate.name}')
        if actual['sha256'] != expected['sha256']:
            raise ValueError(f'M1960 output digest mismatch: {candidate.name}')
    expected_qrels = payload.get('inputs', {}).get('qrels', {})
    actual_qrels = file_signature(qrels)
    if actual_qrels['size'] != expected_qrels.get('size'):
        raise ValueError('M1960 qrels size mismatch')
    if actual_qrels['sha256'] != expected_qrels.get('sha256'):
        raise ValueError('M1960 qrels digest mismatch')
    return payload


def sample_recall_retention(
    reference: Mapping[str, Any],
    quantized: Mapping[str, Any],
) -> float:
    denominator = float(reference['recall_at_100'])
    numerator = float(quantized['recall_at_100'])
    if denominator == 0.0:
        return 1.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def render(payload: Mapping[str, Any]) -> str:
    quality = payload['quality']['official_bmp']
    gate = payload['gate']
    return '\n'.join(
        [
            f"# M1963 Raw M190 Exact BMP: {payload['dataset']}",
            '',
            f"Decision: **{payload['decision']}**",
            '',
            '| NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB@1000 |',
            '| ---: | ---: | ---: | ---: | ---: |',
            '| {ndcg_at_10:.6f} | {map_at_100:.6f} | '
            '{recall_at_100:.6f} | {mrr_at_20:.6f} | '
            '{candidate_upper_bound:.6f} |'.format(**quality),
            '',
            f"- queries: `{payload['surface']['queries']}`",
            f"- documents: `{payload['surface']['documents']}`",
            f"- sampled exactness queries: `{payload['sample']['queries']}`",
            f"- strict-boundary parity: `{payload['exactness']['strict_boundary_match_ratio']:.6f}`",
            f"- sampled quantized Recall retention: `{gate['sample_recall_retention']:.6f}`",
            f"- BMP p50/p95: `{payload['latency']['p50_ms']:.3f}` / `{payload['latency']['p95_ms']:.3f} ms`",
            f"- index bytes/document: `{payload['index']['bytes_per_document']:.1f}`",
            '',
            'All official queries contribute to quality and latency. Float and',
            'exhaustive integer scoring are limited to the frozen deterministic',
            'sample and serve only as quantization/exactness diagnostics.',
            '',
        ]
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    from bmp import Searcher

    if args.block_size != LOCKED_BLOCK_SIZE:
        raise ValueError('M1963 block size is locked to 16')
    if args.top_k != LOCKED_TOP_K or args.candidate_k != LOCKED_CANDIDATE_K:
        raise ValueError('M1963 top-k/candidate-k are locked to 100/1000')
    if args.alpha != 1.0 or args.beta != 1.0:
        raise ValueError('M1963 alpha and beta are locked to 1.0')
    if args.audit_sample_queries != 16:
        raise ValueError('M1963 audit sample is locked to 16 queries')
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    validate_source_manifest(
        args.source_manifest,
        dataset=args.dataset,
        documents=args.documents,
        queries=args.queries,
        document_ids=args.document_ids,
        query_ids=args.query_ids,
        qrels=args.qrels,
    )
    log('loading frozen raw M190 sparse matrices')
    float_documents = sparse.load_npz(args.documents).tocsr()
    float_queries = sparse.load_npz(args.queries).tocsr()
    document_ids = read_ids(args.document_ids)
    query_ids = read_ids(args.query_ids)
    qrels = load_qrels(args.qrels)
    if float_documents.shape[0] != len(document_ids):
        raise ValueError('document row count mismatch')
    if float_queries.shape[0] != len(query_ids):
        raise ValueError('query row count mismatch')
    if float_documents.shape[1] != float_queries.shape[1]:
        raise ValueError('document/query vocabulary mismatch')
    if set(query_ids) != set(qrels):
        raise ValueError('query IDs do not exactly match qrels')
    document_set = set(document_ids)
    if any(
        document_id not in document_set
        for row in qrels.values()
        for document_id in row
    ):
        raise ValueError('qrels reference a missing document')

    documents, document_scale = quantize_documents(float_documents)
    documents_i32 = documents.astype(np.int32)
    quantized_queries = [
        quantize_query(float_queries.getrow(offset))
        for offset in range(len(query_ids))
    ]
    query_payloads = [
        bmp_query(float_queries.getrow(offset))
        for offset in range(len(query_ids))
    ]
    expected_manifest = index_manifest(
        args,
        documents=documents,
        document_ids=document_ids,
        quantization_scale=document_scale,
    )
    manifest_path = args.index.with_suffix(args.index.suffix + '.manifest.json')
    build = build_index(
        args.index,
        manifest_path,
        expected_manifest,
        documents,
        document_ids,
        block_size=args.block_size,
    )

    log('loading official BMP index')
    load_started = time.perf_counter()
    searcher = Searcher(args.index)
    load_seconds = time.perf_counter() - load_started
    for query in query_payloads[:args.warmup_queries]:
        searcher.search(query, args.top_k, args.alpha, args.beta)

    sample_offsets = deterministic_sample_offsets(
        len(query_ids),
        args.audit_sample_queries,
    )
    sample_set = set(sample_offsets)
    sampled_bmp: dict[int, tuple[Sequence[str], Sequence[float]]] = {}
    quality_rows = []
    latencies_ms = []
    log(f'benchmarking native queries={len(query_ids)}')
    for offset, query_id in enumerate(query_ids):
        started = time.perf_counter_ns()
        top_ids, top_scores = searcher.search(
            query_payloads[offset],
            args.top_k,
            args.alpha,
            args.beta,
        )
        latencies_ms.append((time.perf_counter_ns() - started) / 1.0e6)
        candidate_ids, _candidate_scores = searcher.search(
            query_payloads[offset],
            args.candidate_k,
            args.alpha,
            args.beta,
        )
        quality_rows.append(
            quality_metrics(
                candidate_ids,
                set(candidate_ids),
                qrels[query_id],
            )
        )
        if offset in sample_set:
            sampled_bmp[offset] = (tuple(top_ids), tuple(top_scores))
        if (offset + 1) % 500 == 0:
            log(f'queried={offset + 1}/{len(query_ids)}')

    id_to_offset = {
        document_id: offset
        for offset, document_id in enumerate(document_ids)
    }
    audits = []
    float_rows = []
    quantized_rows = []
    log(f'auditing deterministic sample={len(sample_offsets)}')
    for offset in sample_offsets:
        integer_scores = (
            documents_i32 @ quantized_queries[offset].T
        ).toarray().reshape(-1)
        integer_order = exact_topk_indices(
            integer_scores,
            document_ids,
            args.candidate_k,
        )
        bmp_ids, bmp_scores = sampled_bmp[offset]
        audits.append(
            audit_topk(
                integer_scores,
                integer_order,
                bmp_ids,
                bmp_scores,
                id_to_offset,
                top_k=args.top_k,
            )
        )
        integer_ranking = [document_ids[index] for index in integer_order]
        quantized_rows.append(
            quality_metrics(
                integer_ranking,
                set(integer_ranking),
                qrels[query_ids[offset]],
            )
        )
        float_scores = (
            float_documents @ float_queries.getrow(offset).T
        ).toarray().reshape(-1)
        float_order = exact_topk_indices(
            float_scores,
            document_ids,
            args.candidate_k,
        )
        float_ranking = [document_ids[index] for index in float_order]
        float_rows.append(
            quality_metrics(
                float_ranking,
                set(float_ranking),
                qrels[query_ids[offset]],
            )
        )

    exactness = summarize_audits(audits)
    float_sample = mean_fields(float_rows)
    quantized_sample = mean_fields(quantized_rows)
    recall_retention = sample_recall_retention(
        float_sample,
        quantized_sample,
    )
    latency = latency_summary(latencies_ms)
    exactness_pass = all(
        math.isclose(float(exactness[key]), 1.0, abs_tol=0.0)
        for key in (
            'known_ids_ratio',
            'returned_score_match_ratio',
            'score_multiset_match_ratio',
            'strict_boundary_match_ratio',
        )
    ) and exactness['min_returned'] == args.top_k
    bytes_per_document = args.index.stat().st_size / len(document_ids)
    gate = {
        'exactness_pass': exactness_pass,
        'sample_recall_retention': recall_retention,
        'sample_recall_retention_pass': (
            recall_retention >= MIN_SAMPLE_RECALL_RETENTION
        ),
        'bmp_p95_pass': latency['p95_ms'] <= MAX_P95_MS,
        'bytes_per_document_pass': (
            bytes_per_document <= MAX_BYTES_PER_DOCUMENT
        ),
        'finite_cost_pass': bool(
            math.isfinite(latency['p95_ms'])
            and math.isfinite(bytes_per_document)
            and latency['p95_ms'] > 0.0
            and bytes_per_document > 0.0
        ),
    }
    if not exactness_pass:
        decision = 'stop_repair_bmp_exactness'
    elif not gate['sample_recall_retention_pass']:
        decision = 'stop_repair_quantization'
    elif not all(
        gate[key]
        for key in (
            'bmp_p95_pass',
            'bytes_per_document_pass',
            'finite_cost_pass',
        )
    ):
        decision = 'retain_quality_diagnose_engine_cost'
    else:
        decision = 'accept_dataset_native_raw_m190'

    payload = {
        'schema': SCHEMA,
        'dataset': args.dataset,
        'decision': decision,
        'checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
        'inputs': {
            'documents': file_signature(args.documents),
            'queries': file_signature(args.queries),
            'document_ids': file_signature(args.document_ids),
            'query_ids': file_signature(args.query_ids),
            'qrels': file_signature(args.qrels),
            'source_manifest': file_signature(args.source_manifest),
            'engine_patch': file_signature(args.engine_patch),
        },
        'surface': {
            'documents': len(document_ids),
            'queries': len(query_ids),
            'query_ids_sha256': query_ids_digest(query_ids),
            'vocabulary': documents.shape[1],
            'document_nonzeros': int(documents.nnz),
            'query_nonzeros': int(float_queries.nnz),
            'document_quantization_scale': document_scale,
            'score_accumulator': 'u32',
        },
        'sample': {
            'queries': len(sample_offsets),
            'offsets': list(sample_offsets),
            'query_ids': [query_ids[offset] for offset in sample_offsets],
            'float_quality': float_sample,
            'quantized_quality': quantized_sample,
        },
        'quality': {'official_bmp': mean_fields(quality_rows)},
        'exactness': exactness,
        'latency': latency,
        'index': {
            **build,
            'path': str(args.index.resolve()),
            'bytes': args.index.stat().st_size,
            'bytes_per_document': bytes_per_document,
            'load_seconds': load_seconds,
            'peak_rss_bytes_after_queries': rss_bytes(),
        },
        'gate': gate,
        'qrels_usage': 'evaluation_only',
        'quality_surface': 'all_queries_official_bmp_top1000',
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
    return payload


def main() -> None:
    payload = run(parse_args())
    log(
        f"decision={payload['decision']} "
        f"recall={payload['quality']['official_bmp']['recall_at_100']:.6f} "
        f"p95={payload['latency']['p95_ms']:.3f}ms"
    )


if __name__ == '__main__':
    main()
