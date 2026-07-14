#!/usr/bin/env python3
"""Strictly validate an M1918 checkpoint cache against an M1917 surface."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
from scipy import sparse

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_m1520_ursi_codebook import iter_text_rows


SCHEMA = 'm1918_checkpoint_surface_audit_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--documents-manifest', type=Path, required=True)
    parser.add_argument('--queries-manifest', type=Path, required=True)
    parser.add_argument('--candidate-documents-source', type=Path, required=True)
    parser.add_argument('--candidate-queries-source', type=Path, required=True)
    parser.add_argument('--baseline-surface', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    return parser.parse_args()


def signature(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return {
        'path': str(path.resolve()),
        'sha256': digest.hexdigest(),
        'size': path.stat().st_size,
    }


def load_mapping(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'invalid JSON object: {path}')
    return payload


def read_ids(path: Path) -> list[str]:
    values = [value for value in path.read_text().splitlines() if value]
    if len(values) != len(set(values)):
        raise ValueError(f'duplicate IDs: {path}')
    return values


def canonical_text_signature(
    path: Path,
    *,
    dataset: str,
    kind: str,
) -> dict[str, Any]:
    prefix = f'beir15:{dataset}:{kind}:'
    digest = hashlib.sha256()
    row_count = 0
    seen: set[str] = set()
    for row in iter_text_rows(path, allow_empty=kind == 'd'):
        row_id = row.row_id.removeprefix(prefix)
        if row_id in seen:
            raise ValueError(f'duplicate source ID: {path} {row_id}')
        seen.add(row_id)
        canonical = json.dumps(
            [row_id, row.text],
            ensure_ascii=False,
            separators=(',', ':'),
        )
        digest.update(canonical.encode('utf-8'))
        digest.update(b'\n')
        row_count += 1
    return {
        'path': str(path.resolve()),
        'rows': row_count,
        'semantic_sha256': digest.hexdigest(),
    }


def validate_cache_manifest(
    trained: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    kind: str,
    checkpoint: Path,
    candidate_source: Path,
) -> None:
    expected_length = 256 if kind == 'documents' else 128
    if int(trained.get('max_length', -1)) != expected_length:
        raise ValueError(f'{kind} max length mismatch')
    if trained.get('zero_special_token_dimensions') is not True:
        raise ValueError(f'{kind} special dimensions were not zeroed')
    if int(trained['input']['size']) != candidate_source.stat().st_size:
        raise ValueError(f'{kind} cache source size mismatch')
    if int(trained['model_weights']['size']) != int(
        baseline['model_weights']['size']
    ):
        raise ValueError(f'{kind} base model size mismatch')
    checkpoint_row = trained.get('checkpoint')
    if not isinstance(checkpoint_row, dict):
        raise ValueError(f'{kind} cache lacks checkpoint signature')
    if int(checkpoint_row.get('size', -1)) != checkpoint.stat().st_size:
        raise ValueError(f'{kind} checkpoint size mismatch')


def matrix_stats(path: Path, rows: int) -> dict[str, Any]:
    matrix = sparse.load_npz(path).tocsr()
    if matrix.shape != (rows, 30522):
        raise ValueError(f'matrix shape mismatch: {path} {matrix.shape}')
    if matrix.nnz == 0:
        raise ValueError(f'empty sparse matrix: {path}')
    if any(not math.isfinite(float(value)) or value <= 0.0 for value in matrix.data):
        raise ValueError(f'non-positive or non-finite impact: {path}')
    return {
        'rows': rows,
        'columns': matrix.shape[1],
        'nonzero': int(matrix.nnz),
        'mean_nonzero': matrix.nnz / max(rows, 1),
    }


def surface_delta_stats(
    reference_path: Path,
    candidate_path: Path,
) -> dict[str, float]:
    reference = sparse.load_npz(reference_path).tocsr().astype(np.float64)
    candidate = sparse.load_npz(candidate_path).tocsr().astype(np.float64)
    if reference.shape != candidate.shape:
        raise ValueError('reference/candidate matrix shape mismatch')
    reference_support = reference.copy()
    candidate_support = candidate.copy()
    reference_support.data.fill(1.0)
    candidate_support.data.fill(1.0)
    intersection = np.asarray(
        reference_support.multiply(candidate_support).sum(axis=1)
    ).reshape(-1)
    reference_nonzero = np.diff(reference.indptr).astype(np.float64)
    candidate_nonzero = np.diff(candidate.indptr).astype(np.float64)
    support_recall = intersection / np.maximum(reference_nonzero, 1.0)
    dot = np.asarray(reference.multiply(candidate).sum(axis=1)).reshape(-1)
    reference_norm = np.sqrt(
        np.asarray(reference.multiply(reference).sum(axis=1)).reshape(-1)
    )
    candidate_norm = np.sqrt(
        np.asarray(candidate.multiply(candidate).sum(axis=1)).reshape(-1)
    )
    cosine = dot / np.maximum(reference_norm * candidate_norm, 1.0e-12)
    rows = max(reference.shape[0], 1)
    return {
        'reference_mean_nonzero': float(reference_nonzero.mean()),
        'candidate_mean_nonzero': float(candidate_nonzero.mean()),
        'mean_nonzero_ratio': float(
            candidate_nonzero.mean() / max(reference_nonzero.mean(), 1.0e-12)
        ),
        'support_recall_mean': float(support_recall.mean()),
        'support_recall_p05': float(np.quantile(support_recall, 0.05)),
        'support_cosine_mean': float(cosine.mean()),
        'support_cosine_p05': float(np.quantile(cosine, 0.05)),
        'reference_max_df_ratio': float(
            reference_support.getnnz(axis=0).max(initial=0) / rows
        ),
        'candidate_max_df_ratio': float(
            candidate_support.getnnz(axis=0).max(initial=0) / rows
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    baseline_manifest = load_mapping(args.baseline_surface / 'manifest.json')
    if baseline_manifest.get('dataset') != args.dataset:
        raise ValueError('baseline dataset mismatch')
    documents_manifest = load_mapping(args.documents_manifest)
    queries_manifest = load_mapping(args.queries_manifest)
    validate_cache_manifest(
        documents_manifest,
        baseline_manifest['cache_manifests']['documents'],
        kind='documents',
        checkpoint=args.checkpoint,
        candidate_source=args.candidate_documents_source,
    )
    validate_cache_manifest(
        queries_manifest,
        baseline_manifest['cache_manifests']['queries'],
        kind='queries',
        checkpoint=args.checkpoint,
        candidate_source=args.candidate_queries_source,
    )
    if documents_manifest['checkpoint'] != queries_manifest['checkpoint']:
        raise ValueError('document and query checkpoint signatures differ')

    baseline_documents_source = Path(
        baseline_manifest['source_documents']['path']
    )
    baseline_queries_source = Path(baseline_manifest['source_queries']['path'])
    document_sources = {
        'baseline': canonical_text_signature(
            baseline_documents_source,
            dataset=args.dataset,
            kind='d',
        ),
        'candidate': canonical_text_signature(
            args.candidate_documents_source,
            dataset=args.dataset,
            kind='d',
        ),
    }
    query_sources = {
        'baseline': canonical_text_signature(
            baseline_queries_source,
            dataset=args.dataset,
            kind='q',
        ),
        'candidate': canonical_text_signature(
            args.candidate_queries_source,
            dataset=args.dataset,
            kind='q',
        ),
    }
    for kind, sources in (
        ('documents', document_sources),
        ('queries', query_sources),
    ):
        if sources['baseline']['rows'] != sources['candidate']['rows']:
            raise ValueError(f'{kind} canonical row count mismatch')
        if (
            sources['baseline']['semantic_sha256']
            != sources['candidate']['semantic_sha256']
        ):
            raise ValueError(f'{kind} canonical content mismatch')

    prefix = args.baseline_surface / args.dataset
    document_ids = read_ids(prefix.with_suffix('.document_ids.txt'))
    query_ids = read_ids(prefix.with_suffix('.query_ids.txt'))
    payload = {
        'schema': SCHEMA,
        'decision': 'validated_m1918_checkpoint_surface',
        'dataset': args.dataset,
        'checkpoint': signature(args.checkpoint),
        'documents': {
            'file': signature(args.documents),
            'matrix': matrix_stats(args.documents, len(document_ids)),
        },
        'queries': {
            'file': signature(args.queries),
            'matrix': matrix_stats(args.queries, len(query_ids)),
        },
        'source_identity': {
            'documents': document_sources,
            'queries': query_sources,
        },
        'surface_delta': {
            'documents': surface_delta_stats(
                Path(baseline_manifest['documents']['path']),
                args.documents,
            ),
            'queries': surface_delta_stats(
                Path(baseline_manifest['queries']['path']),
                args.queries,
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return payload


def main() -> int:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
