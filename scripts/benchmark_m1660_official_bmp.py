#!/usr/bin/env python3
"""Benchmark the official BMP engine on a frozen learned-sparse surface."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import resource
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from audit_m1520_ursi_posting_surface import mean_fields, quality_metrics


SCHEMA = 'm1660_official_bmp_engine_v1'
DOCUMENT_MAX_WEIGHT = 255
QUERY_MAX_WEIGHT = 32
LOCKED_BLOCK_SIZE = 16
LOCKED_TOP_K = 100
LOCKED_CANDIDATE_K = 1000
SCORE_ACCUMULATOR = 'u32'
U16_MAX = int(np.iinfo(np.uint16).max)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--document-ids', type=Path, required=True)
    parser.add_argument('--query-ids', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--float-reference', type=Path, required=True)
    parser.add_argument('--dataset', default='fiqa')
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
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=1.0)
    return parser.parse_args()


def log(message: str) -> None:
    print(f'[m1660] {message}', flush=True)


def file_signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {
        'path': str(path.resolve()),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
        'sha256': digest.hexdigest(),
    }


def read_ids(path: Path) -> tuple[str, ...]:
    row_ids = tuple(
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    )
    if len(row_ids) != len(set(row_ids)):
        raise ValueError(f'duplicate row id: {path}')
    return row_ids


def load_qrels(path: Path) -> dict[str, dict[str, float]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'qrels must be an object: {path}')
    return {
        str(query_id): {
            str(doc_id): float(relevance)
            for doc_id, relevance in documents.items()
        }
        for query_id, documents in payload.items()
    }


def quantize_documents(
    documents: sparse.csr_matrix,
) -> tuple[sparse.csr_matrix, float]:
    if documents.nnz == 0:
        raise ValueError('document matrix is empty')
    if not np.all(np.isfinite(documents.data)):
        raise ValueError('document matrix has non-finite values')
    if float(documents.data.min()) <= 0.0:
        raise ValueError('document sparse values must be positive')
    global_max = float(documents.data.max())
    quantized = documents.copy()
    quantized.data = np.clip(
        np.rint(
            quantized.data.astype(np.float64)
            / global_max
            * DOCUMENT_MAX_WEIGHT
        ),
        1,
        DOCUMENT_MAX_WEIGHT,
    ).astype(np.uint8)
    quantized.sort_indices()
    return quantized, global_max / DOCUMENT_MAX_WEIGHT


def quantize_query(query: sparse.csr_matrix) -> sparse.csr_matrix:
    if query.shape[0] != 1:
        raise ValueError('query must contain exactly one row')
    if query.nnz == 0:
        raise ValueError('query must contain at least one posting')
    if not np.all(np.isfinite(query.data)):
        raise ValueError('query has non-finite values')
    query_max = np.float32(query.data.max())
    if query_max <= 0.0:
        raise ValueError('query sparse values must be positive')
    quantized = query.copy()
    scale = np.float32(QUERY_MAX_WEIGHT) / query_max
    quantized.data = np.clip(
        np.ceil(quantized.data.astype(np.float32) * scale),
        1,
        QUERY_MAX_WEIGHT,
    ).astype(np.int32)
    quantized.sort_indices()
    return quantized


def bmp_query(query: sparse.csr_matrix) -> dict[str, float]:
    return {
        f't{int(term)}': float(value)
        for term, value in zip(query.indices, query.data, strict=True)
    }


def rank_indices(
    scores: np.ndarray,
    row_ids: Sequence[str],
    limit: int,
) -> np.ndarray:
    if scores.shape != (len(row_ids),):
        raise ValueError('score and row-id shapes differ')
    order = np.lexsort((np.asarray(row_ids), -scores))
    return order[:limit].astype(np.int64, copy=False)


def audit_topk(
    exact_scores: np.ndarray,
    exact_order: np.ndarray,
    bmp_ids: Sequence[str],
    bmp_scores: Sequence[float],
    id_to_offset: Mapping[str, int],
    *,
    top_k: int,
) -> dict[str, Any]:
    if len(exact_order) < top_k:
        raise ValueError('exact ranking is shorter than top-k')
    expected_scores = exact_scores[exact_order[:top_k]].astype(np.int64)
    returned_offsets = np.asarray(
        [id_to_offset.get(doc_id, -1) for doc_id in bmp_ids],
        dtype=np.int64,
    )
    known_ids = bool(np.all(returned_offsets >= 0))
    returned_values = np.asarray(bmp_scores, dtype=np.int64)
    if known_ids:
        actual_values = exact_scores[returned_offsets].astype(np.int64)
        returned_score_match = bool(np.array_equal(actual_values, returned_values))
    else:
        actual_values = np.empty(0, dtype=np.int64)
        returned_score_match = False
    score_multiset_match = bool(
        len(returned_values) == top_k
        and np.array_equal(
            np.sort(returned_values)[::-1],
            np.sort(expected_scores)[::-1],
        )
    )
    boundary_score = int(expected_scores[-1])
    mandatory = set(np.flatnonzero(exact_scores > boundary_score).tolist())
    returned = set(returned_offsets[returned_offsets >= 0].tolist())
    strict_boundary_match = mandatory.issubset(returned)
    exact_set = set(exact_order[:top_k].tolist())
    return {
        'known_ids': known_ids,
        'returned': len(bmp_ids),
        'returned_score_match': returned_score_match,
        'score_multiset_match': score_multiset_match,
        'strict_boundary_match': strict_boundary_match,
        'boundary_score': boundary_score,
        'boundary_tie_documents': int(
            np.count_nonzero(exact_scores == boundary_score)
        ),
        'set_overlap': len(exact_set & returned) / max(top_k, 1),
    }


def latency_summary(values_ms: Sequence[float]) -> dict[str, float]:
    if not values_ms:
        raise ValueError('latency surface is empty')
    values = np.asarray(values_ms, dtype=np.float64)
    return {
        'mean_ms': float(np.mean(values)),
        'p50_ms': float(np.percentile(values, 50)),
        'p95_ms': float(np.percentile(values, 95)),
        'p99_ms': float(np.percentile(values, 99)),
        'min_ms': float(np.min(values)),
        'max_ms': float(np.max(values)),
    }


def rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == 'darwin':
        return int(value)
    return int(value * 1024)


def index_manifest(
    args: argparse.Namespace,
    *,
    documents: sparse.csr_matrix,
    document_ids: Sequence[str],
    quantization_scale: float,
) -> dict[str, Any]:
    return {
        'schema': f'{SCHEMA}_index_v1',
        'bmp_distribution_version': importlib.metadata.version('bmp'),
        'bmp_source_commit': 'c0a17ffc',
        'bmp_engine_patch': file_signature(args.engine_patch),
        'block_size': args.block_size,
        'compress_range': True,
        'document_max_weight': DOCUMENT_MAX_WEIGHT,
        'document_quantization': 'global_max_round_clip_nonzero',
        'document_quantization_scale': quantization_scale,
        'score_accumulator': SCORE_ACCUMULATOR,
        'documents': file_signature(args.documents),
        'document_ids': file_signature(args.document_ids),
        'shape': list(documents.shape),
        'nonzeros': int(documents.nnz),
        'rows': len(document_ids),
    }


def build_index(
    index_path: Path,
    manifest_path: Path,
    expected_manifest: Mapping[str, Any],
    documents: sparse.csr_matrix,
    document_ids: Sequence[str],
    *,
    block_size: int,
) -> dict[str, Any]:
    from bmp import Indexer

    if index_path.is_file() or manifest_path.is_file():
        if not index_path.is_file() or not manifest_path.is_file():
            raise RuntimeError('BMP index or manifest is incomplete')
        actual = json.loads(manifest_path.read_text(encoding='utf-8'))
        if actual != expected_manifest:
            raise RuntimeError('existing BMP index manifest is stale')
        log(f'reusing validated index path={index_path}')
        return {
            'built': False,
            'build_seconds': 0.0,
            'peak_rss_bytes': rss_bytes(),
        }

    index_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    indexer = Indexer(index_path, bsize=block_size, compress_range=True)
    for offset, doc_id in enumerate(document_ids):
        row = documents.getrow(offset)
        vector = {
            f't{int(term)}': int(value)
            for term, value in zip(row.indices, row.data, strict=True)
        }
        indexer.add_document(doc_id, vector)
        if (offset + 1) % 5000 == 0:
            log(f'indexed documents={offset + 1}/{len(document_ids)}')
    indexer.finish()
    build_seconds = time.perf_counter() - started
    manifest_path.write_text(
        json.dumps(expected_manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return {
        'built': True,
        'build_seconds': build_seconds,
        'peak_rss_bytes': rss_bytes(),
    }


def float_reference(path: Path, dataset: str = 'fiqa') -> dict[str, float]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    for row in payload.get('datasets', []):
        if row.get('dataset') == dataset:
            return {
                key: float(value)
                for key, value in row['splade']['quality'].items()
            }
    raise ValueError(f'{dataset} float reference missing: {path}')


def summarize_audits(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = (
        'known_ids',
        'returned_score_match',
        'score_multiset_match',
        'strict_boundary_match',
    )
    return {
        f'{key}_ratio': statistics.fmean(float(row[key]) for row in rows)
        for key in keys
    } | {
        'mean_set_overlap': statistics.fmean(
            float(row['set_overlap']) for row in rows
        ),
        'mean_boundary_tie_documents': statistics.fmean(
            float(row['boundary_tie_documents']) for row in rows
        ),
        'min_returned': min(int(row['returned']) for row in rows),
    }


def report_markdown(payload: Mapping[str, Any]) -> str:
    quality = payload['quality']
    latency = payload['latency']
    gate = payload['gate']
    return '\n'.join(
        [
            '# M1660 Official BMP FiQA Benchmark',
            '',
            f"Decision: **{payload['decision']}**",
            '',
            '## Quality',
            '',
            '| Surface | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB@1000 |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
            *[
                '| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |'.format(
                    name,
                    row['ndcg_at_10'],
                    row['map_at_100'],
                    row['recall_at_100'],
                    row['mrr_at_20'],
                    row['candidate_upper_bound'],
                )
                for name, row in quality.items()
            ],
            '',
            '## Exactness And Cost',
            '',
            f"- Queries: `{payload['surface']['queries']}`",
            f"- Strict-boundary parity: `{payload['exactness']['strict_boundary_match_ratio']:.6f}`",
            f"- Score-multiset parity: `{payload['exactness']['score_multiset_match_ratio']:.6f}`",
            f"- Returned-score parity: `{payload['exactness']['returned_score_match_ratio']:.6f}`",
            f"- BMP p95: `{latency['bmp']['p95_ms']:.3f} ms`",
            f"- Exhaustive p95: `{latency['exhaustive']['p95_ms']:.3f} ms`",
            f"- Index bytes: `{payload['index']['bytes']}`",
            f"- Index bytes/document: `{payload['index']['bytes_per_document']:.1f}`",
            f"- Build seconds: `{payload['index']['build_seconds']:.3f}`",
            f"- Load seconds: `{payload['index']['load_seconds']:.3f}`",
            '',
            '## Gate',
            '',
            *[f'- {key}: `{value}`' for key, value in gate.items()],
            '',
            'Document order is the source order. Official BP ordering was not applied.',
            '',
        ]
    )


def validate_locked_args(args: argparse.Namespace) -> None:
    if args.block_size != LOCKED_BLOCK_SIZE:
        raise ValueError('M1660 block size is locked to 16')
    if args.top_k != LOCKED_TOP_K:
        raise ValueError('M1660 top-k is locked to 100')
    if args.candidate_k != LOCKED_CANDIDATE_K:
        raise ValueError('M1660 candidate-k is locked to 1000')
    if args.alpha != 1.0 or args.beta != 1.0:
        raise ValueError('M1660 alpha and beta are locked to 1.0')


def run(args: argparse.Namespace) -> dict[str, Any]:
    from bmp import Searcher

    validate_locked_args(args)
    summary_path = args.output_dir / 'summary.json'
    if summary_path.exists():
        raise RuntimeError(f'refusing to overwrite summary: {summary_path}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log('loading frozen sparse matrices')
    float_documents = sparse.load_npz(args.documents).tocsr()
    float_queries = sparse.load_npz(args.queries).tocsr()
    document_ids = read_ids(args.document_ids)
    query_ids = read_ids(args.query_ids)
    if float_documents.shape[0] != len(document_ids):
        raise ValueError('document row count mismatch')
    if float_queries.shape[0] != len(query_ids):
        raise ValueError('query row count mismatch')
    if float_documents.shape[1] != float_queries.shape[1]:
        raise ValueError('document/query vocabulary mismatch')
    if float_documents.shape[1] >= 2**16:
        raise ValueError('official BMP term ids require fewer than 65536 terms')
    qrels = load_qrels(args.qrels)
    if set(query_ids) != set(qrels):
        raise ValueError('query IDs do not exactly match qrels')

    documents, document_scale = quantize_documents(float_documents)
    documents_i32 = documents.astype(np.int32)
    queries = [quantize_query(float_queries.getrow(i)) for i in range(len(query_ids))]
    query_payloads = [bmp_query(float_queries.getrow(i)) for i in range(len(query_ids))]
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

    bmp_results = []
    bmp_latencies = []
    log(f'benchmarking BMP queries={len(query_ids)}')
    for query in query_payloads:
        started = time.perf_counter_ns()
        doc_ids, scores = searcher.search(
            query,
            args.top_k,
            args.alpha,
            args.beta,
        )
        bmp_latencies.append((time.perf_counter_ns() - started) / 1.0e6)
        bmp_results.append((doc_ids, scores))

    id_to_offset = {doc_id: index for index, doc_id in enumerate(document_ids)}
    exhaustive_rows = []
    bmp_rows = []
    audits = []
    exhaustive_latencies = []
    failures = []
    maximum_integer_score = 0
    queries_exceeding_u16 = 0
    log('auditing exhaustive integer parity and quality')
    for offset, query_id in enumerate(query_ids):
        query = queries[offset]
        started = time.perf_counter_ns()
        scores = (documents_i32 @ query.T).toarray().reshape(-1)
        query_maximum = int(np.max(scores, initial=0))
        maximum_integer_score = max(maximum_integer_score, query_maximum)
        if query_maximum > U16_MAX:
            queries_exceeding_u16 += 1
        exact_order = rank_indices(
            scores,
            document_ids,
            args.candidate_k,
        )
        exhaustive_latencies.append(
            (time.perf_counter_ns() - started) / 1.0e6
        )
        exact_ranking = [document_ids[index] for index in exact_order]
        touched = {
            document_ids[index]
            for index in np.flatnonzero(scores > 0).tolist()
        }
        exhaustive_rows.append(
            quality_metrics(exact_ranking, touched, qrels[query_id])
        )
        bmp_ids, bmp_scores = bmp_results[offset]
        audit = audit_topk(
            scores,
            exact_order,
            bmp_ids,
            bmp_scores,
            id_to_offset,
            top_k=args.top_k,
        )
        audits.append(audit)
        candidate_ids, _candidate_scores = searcher.search(
            query_payloads[offset],
            args.candidate_k,
            args.alpha,
            args.beta,
        )
        bmp_rows.append(
            quality_metrics(candidate_ids, set(candidate_ids), qrels[query_id])
        )
        if not all(
            bool(audit[key])
            for key in (
                'known_ids',
                'returned_score_match',
                'score_multiset_match',
                'strict_boundary_match',
            )
        ) and len(failures) < 20:
            failures.append({'query_id': query_id, **audit})
        if (offset + 1) % 100 == 0:
            log(f'audited queries={offset + 1}/{len(query_ids)}')

    exactness = summarize_audits(audits)
    exhaustive_quality = mean_fields(exhaustive_rows)
    bmp_quality = mean_fields(bmp_rows)
    reference_quality = float_reference(args.float_reference, args.dataset)
    recall_retention = (
        exhaustive_quality['recall_at_100']
        / reference_quality['recall_at_100']
    )
    bmp_latency = latency_summary(bmp_latencies)
    exhaustive_latency = latency_summary(exhaustive_latencies)
    exactness_pass = all(
        math.isclose(float(exactness[key]), 1.0, abs_tol=0.0)
        for key in (
            'known_ids_ratio',
            'returned_score_match_ratio',
            'score_multiset_match_ratio',
            'strict_boundary_match_ratio',
        )
    )
    quality_pass = recall_retention >= 0.98
    cost_pass = bmp_latency['p95_ms'] < exhaustive_latency['p95_ms']
    gate = {
        'all_queries_returned': exactness['min_returned'] == args.top_k,
        'exactness_pass': exactness_pass,
        'quantized_recall_retention': recall_retention,
        'quantized_recall_pass': quality_pass,
        'bmp_faster_than_exhaustive_p95': cost_pass,
        'finite_index_and_latency': bool(
            args.index.stat().st_size > 0
            and math.isfinite(bmp_latency['p95_ms'])
        ),
    }
    if not exactness_pass or not gate['all_queries_returned']:
        decision = 'stop_and_diagnose_official_bmp_exactness'
    elif not quality_pass:
        decision = 'retain_bmp_redesign_training_time_quantization'
    elif not cost_pass:
        decision = 'authorize_one_official_bp_ordering_test'
    else:
        decision = 'authorize_large_standard_learned_sparse_reproduction'

    payload = {
        'schema': SCHEMA,
        'decision': decision,
        'arguments': vars(args) | {
            key: str(value)
            for key, value in vars(args).items()
            if isinstance(value, Path)
        },
        'inputs': {
            'documents': file_signature(args.documents),
            'queries': file_signature(args.queries),
            'document_ids': file_signature(args.document_ids),
            'query_ids': file_signature(args.query_ids),
            'qrels': file_signature(args.qrels),
            'float_reference': file_signature(args.float_reference),
            'engine_patch': file_signature(args.engine_patch),
        },
        'surface': {
            'documents': len(document_ids),
            'queries': len(query_ids),
            'vocabulary': documents.shape[1],
            'document_nonzeros': int(documents.nnz),
            'query_nonzeros': int(float_queries.nnz),
            'document_max_float': float(float_documents.data.max()),
            'document_quantization_scale': document_scale,
            'document_max_quantized': int(documents.data.max()),
            'query_max_quantized': QUERY_MAX_WEIGHT,
            'query_quantization_arithmetic': 'f32_matching_bmp_binding',
            'score_accumulator': SCORE_ACCUMULATOR,
            'maximum_integer_score': maximum_integer_score,
            'queries_exceeding_u16': queries_exceeding_u16,
            'document_order': 'source_order_no_bp',
        },
        'index': {
            **build,
            'path': str(args.index.resolve()),
            'bytes': args.index.stat().st_size,
            'bytes_per_document': (
                args.index.stat().st_size / max(len(document_ids), 1)
            ),
            'load_seconds': load_seconds,
        },
        'latency': {
            'bmp': bmp_latency,
            'exhaustive': exhaustive_latency,
            'p95_speedup': (
                exhaustive_latency['p95_ms'] / bmp_latency['p95_ms']
            ),
        },
        'quality': {
            'float_sparse_reference': reference_quality,
            'quantized_exhaustive': exhaustive_quality,
            'official_bmp': bmp_quality,
        },
        'exactness': exactness,
        'failures': failures,
        'gate': gate,
        'qrels_usage': 'evaluation_only',
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (args.output_dir / 'summary.md').write_text(
        report_markdown(payload),
        encoding='utf-8',
    )
    return payload


def main() -> None:
    payload = run(parse_args())
    log(
        f"decision={payload['decision']} "
        f"parity={payload['exactness']['score_multiset_match_ratio']:.4f} "
        f"bmp_p95={payload['latency']['bmp']['p95_ms']:.3f}ms"
    )


if __name__ == '__main__':
    main()
