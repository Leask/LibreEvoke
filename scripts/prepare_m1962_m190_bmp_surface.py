#!/usr/bin/env python3
"""Compile the frozen M190 learned impacts into an exact BMP surface."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


SCHEMA = 'm1962_m190_bmp_surface_v1'
PARTIAL_SCHEMA = 'm1962_m190_bmp_surface_partial_v1'
SOURCE_SCHEMA = 'm1960_m190_checkpoint_surface_v1'
EXPECTED_CHECKPOINT_SHA256 = (
    '49dfd1e8de9cbbe270c1f98793157101f1892cf3dd32d10033ead66d47e2360b'
)
QUALITY_METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'candidate_upper_bound',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--native-summary', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dataset', default='fiqa')
    return parser.parse_args()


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


def content_signature(path: Path) -> dict[str, Any]:
    signature = file_signature(path)
    return {
        'size': signature['size'],
        'sha256': signature['sha256'],
    }


def read_ids(path: Path) -> tuple[str, ...]:
    row_ids = tuple(
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    )
    if not row_ids or len(row_ids) != len(set(row_ids)):
        raise ValueError(f'empty or duplicate IDs: {path}')
    return row_ids


def load_source_manifest(source_dir: Path, dataset: str) -> dict[str, Any]:
    path = source_dir / 'manifest.json'
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != SOURCE_SCHEMA:
        raise ValueError(f'invalid M1960 manifest schema: {path}')
    if payload.get('config', {}).get('dataset') != dataset:
        raise ValueError(f'M1960 dataset mismatch: {path}')
    checkpoint = payload.get('checkpoint', {}).get('signature', {})
    if checkpoint.get('sha256') != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f'M190 checkpoint mismatch: {path}')
    outputs = {
        str(row['name']): row
        for row in payload.get('outputs', [])
        if isinstance(row, Mapping) and row.get('name')
    }
    for name, expected in outputs.items():
        actual = file_signature(source_dir / name)
        if actual['size'] != expected.get('size'):
            raise ValueError(f'M1960 output size mismatch: {name}')
        if actual['sha256'] != expected.get('sha256'):
            raise ValueError(f'M1960 output digest mismatch: {name}')
    return payload


def normalize_qrels(
    payload: Mapping[str, Mapping[str, Any]],
    *,
    dataset: str,
    query_ids: Sequence[str],
    document_ids: Sequence[str],
) -> dict[str, dict[str, float]]:
    qrels = {
        str(query_id): {
            str(document_id): float(relevance)
            for document_id, relevance in documents.items()
        }
        for query_id, documents in payload.items()
    }
    query_set = set(query_ids)
    if set(qrels) != query_set:
        query_prefix = f'beir15:{dataset}:q:'
        document_prefix = f'beir15:{dataset}:d:'
        qrels = {
            f'{query_prefix}{query_id}': {
                f'{document_prefix}{document_id}': relevance
                for document_id, relevance in documents.items()
            }
            for query_id, documents in qrels.items()
        }
    if set(qrels) != query_set:
        raise ValueError('qrel query IDs do not exactly match the M1960 surface')
    document_set = set(document_ids)
    missing = {
        document_id
        for documents in qrels.values()
        for document_id in documents
        if document_id not in document_set
    }
    if missing:
        raise ValueError(f'qrels reference missing documents: {len(missing)}')
    return qrels


def load_float_reference(
    path: Path,
    *,
    dataset: str,
    query_count: int,
) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('dataset') != dataset:
        raise ValueError(f'native summary dataset mismatch: {path}')
    summary = payload.get('summary')
    if not isinstance(summary, Mapping):
        raise ValueError(f'native summary metrics missing: {path}')
    if int(summary.get('query_count', -1)) != query_count:
        raise ValueError(f'native summary query count mismatch: {path}')
    return {metric: float(summary[metric]) for metric in QUALITY_METRICS}


def validate_sparse_surface(
    documents: sparse.csr_matrix,
    queries: sparse.csr_matrix,
    *,
    document_count: int,
    query_count: int,
) -> None:
    if documents.shape[0] != document_count:
        raise ValueError('M1960 document row count mismatch')
    if queries.shape[0] != query_count:
        raise ValueError('M1960 query row count mismatch')
    if documents.shape[1] != queries.shape[1]:
        raise ValueError('M1960 document/query vocabularies differ')
    if documents.shape[1] >= 65_536:
        raise ValueError('M1960 vocabulary exceeds the BMP u16 namespace')
    for name, matrix in (('documents', documents), ('queries', queries)):
        if matrix.nnz == 0:
            raise ValueError(f'M1960 {name} matrix is empty')
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError(f'M1960 {name} matrix has non-finite impacts')
        if float(matrix.data.min()) <= 0.0:
            raise ValueError(f'M1960 {name} impacts must be positive')


def prepare_staging(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {output_dir}')
    staging = output_dir.with_name(f'{output_dir.name}.partial')
    marker = staging / 'partial.json'
    if staging.exists():
        try:
            payload = json.loads(marker.read_text(encoding='utf-8'))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f'unowned M1962 staging: {staging}') from exc
        if payload.get('schema') != PARTIAL_SCHEMA:
            raise RuntimeError(f'invalid M1962 staging marker: {marker}')
        if payload.get('target') != str(output_dir.resolve()):
            raise RuntimeError(f'invalid M1962 staging target: {marker}')
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    marker.write_text(
        json.dumps(
            {
                'schema': PARTIAL_SCHEMA,
                'target': str(output_dir.resolve()),
            },
            indent=2,
            sort_keys=True,
        )
        + '\n',
        encoding='utf-8',
    )
    return staging


def render(payload: Mapping[str, Any]) -> str:
    surface = payload['surface']
    quality = payload['float_reference']
    return '\n'.join(
        [
            '# M1962 Frozen M190 BMP Surface',
            '',
            'This surface copies the frozen raw M190 learned impacts without',
            'changing support, weights, IDs, or retrieval supervision.',
            '',
            f"- documents: `{surface['documents']}`",
            f"- queries: `{surface['queries']}`",
            f"- vocabulary: `{surface['vocabulary']}`",
            f"- document nnz: `{surface['document_nonzeros']}`",
            f"- query nnz: `{surface['query_nonzeros']}`",
            f"- float Recall@100: `{quality['recall_at_100']:.6f}`",
            f"- checkpoint SHA-256: `{payload['checkpoint_sha256']}`",
            '',
        ]
    )


def main() -> None:
    args = parse_args()
    if args.dataset != 'fiqa':
        raise ValueError('M1962 is locked to complete official FiQA')
    manifest = load_source_manifest(args.source_dir, args.dataset)
    source_files = {
        'documents': args.source_dir / f'{args.dataset}.sae.documents.npz',
        'queries': args.source_dir / f'{args.dataset}.sae.queries.npz',
        'document_ids': args.source_dir / f'{args.dataset}.document_ids.txt',
        'query_ids': args.source_dir / f'{args.dataset}.query_ids.txt',
    }
    document_ids = read_ids(source_files['document_ids'])
    query_ids = read_ids(source_files['query_ids'])
    documents = sparse.load_npz(source_files['documents']).tocsr()
    queries = sparse.load_npz(source_files['queries']).tocsr()
    validate_sparse_surface(
        documents,
        queries,
        document_count=len(document_ids),
        query_count=len(query_ids),
    )
    raw_qrels = json.loads(args.qrels.read_text(encoding='utf-8'))
    qrels = normalize_qrels(
        raw_qrels,
        dataset=args.dataset,
        query_ids=query_ids,
        document_ids=document_ids,
    )
    quality = load_float_reference(
        args.native_summary,
        dataset=args.dataset,
        query_count=len(query_ids),
    )

    staging = prepare_staging(args.output_dir)
    targets = {
        'documents': staging / f'{args.dataset}.documents.npz',
        'queries': staging / f'{args.dataset}.queries.npz',
        'document_ids': staging / f'{args.dataset}.document_ids.txt',
        'query_ids': staging / f'{args.dataset}.query_ids.txt',
    }
    for key, target in targets.items():
        shutil.copy2(source_files[key], target)
    qrels_path = staging / f'{args.dataset}.quality_qrels.json'
    qrels_path.write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    reference_path = staging / 'float_reference.json'
    reference_path.write_text(
        json.dumps(
            {
                'schema': f'{SCHEMA}_float_reference_v1',
                'datasets': [
                    {
                        'dataset': args.dataset,
                        'splade': {'quality': quality},
                    }
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + '\n',
        encoding='utf-8',
    )
    payload = {
        'schema': SCHEMA,
        'dataset': args.dataset,
        'checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256,
        'source_manifest': file_signature(args.source_dir / 'manifest.json'),
        'source_qrels': file_signature(args.qrels),
        'source_native_summary': file_signature(args.native_summary),
        'source_pplx_model': manifest['config']['pplx_model'],
        'surface': {
            'documents': len(document_ids),
            'queries': len(query_ids),
            'vocabulary': documents.shape[1],
            'document_nonzeros': int(documents.nnz),
            'query_nonzeros': int(queries.nnz),
            'document_max_nnz': int(np.diff(documents.indptr).max()),
            'query_max_nnz': int(np.diff(queries.indptr).max()),
            'positive_pairs': sum(len(row) for row in qrels.values()),
        },
        'float_reference': quality,
        'outputs': {
            path.name: content_signature(path)
            for path in (*targets.values(), qrels_path, reference_path)
        },
        'qrels_usage': 'evaluation_only',
        'transform': 'identity_copy_raw_m190_learned_impacts',
    }
    (staging / 'summary.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    (staging / 'summary.md').write_text(render(payload), encoding='utf-8')
    (staging / 'partial.json').unlink()
    staging.replace(args.output_dir)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
