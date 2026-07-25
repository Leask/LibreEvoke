#!/usr/bin/env python3
"""Materialize an ID-bound packed INT4 compact-dense payload."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research_sae_m1970_compact_dense_cascade_oracle import (
    l2_normalize,
    load_embeddings,
    load_principal_basis,
    quantize_rows,
)


SCHEMA = 'm1972_compact_dense_payload_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build an M1972 packed INT4 document/query artifact.',
    )
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--dense-documents', type=Path, required=True)
    parser.add_argument('--dense-queries', type=Path, required=True)
    parser.add_argument('--projection-basis', type=Path, required=True)
    parser.add_argument('--expected-document-ids', type=Path)
    parser.add_argument('--expected-query-ids', type=Path)
    parser.add_argument(
        '--expected-document-id-mode',
        choices=('order', 'set'),
        default='order',
    )
    parser.add_argument(
        '--expected-query-id-mode',
        choices=('order', 'set'),
        default='order',
    )
    parser.add_argument('--dimensions', type=int, default=256)
    parser.add_argument('--output-dir', type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path),
        'sha256': sha256_file(path),
        'size': stat.st_size,
        'mtime_ns': stat.st_mtime_ns,
    }


def read_ids(path: Path) -> tuple[str, ...]:
    ids = tuple(
        line.strip()
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    )
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'{path}: IDs must be non-empty and unique')
    return ids


def verify_expected_ids(
    actual: Sequence[str],
    expected_path: Path | None,
    *,
    label: str,
    mode: str = 'order',
) -> dict[str, Any] | None:
    if expected_path is None:
        return None
    actual_ids = tuple(actual)
    if not actual_ids or len(actual_ids) != len(set(actual_ids)):
        raise ValueError(f'{label} IDs must be non-empty and unique')
    expected = read_ids(expected_path)
    if mode == 'order':
        matches = actual_ids == expected
    elif mode == 'set':
        matches = len(actual_ids) == len(expected) and set(actual_ids) == set(
            expected
        )
    else:
        raise ValueError(f'unsupported expected ID mode: {mode}')
    if not matches:
        raise ValueError(f'{label} IDs do not match {expected_path}')
    identity = file_identity(expected_path)
    identity['validation_mode'] = mode
    return identity


def write_ids(path: Path, ids: Sequence[str]) -> None:
    path.write_text(''.join(f'{value}\n' for value in ids), encoding='utf-8')


def write_float32(path: Path, values: np.ndarray) -> None:
    np.asarray(values, dtype='<f4').tofile(path)


def artifact_identity(path: Path, *, rows: int, width: int) -> dict[str, Any]:
    identity = file_identity(path)
    identity.update({'rows': rows, 'width': width})
    return identity


def materialize(args: argparse.Namespace) -> dict[str, Any]:
    if args.dimensions <= 0:
        raise ValueError('--dimensions must be positive')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    for path in (
        args.dense_documents,
        args.dense_queries,
        args.projection_basis,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    documents = load_embeddings(args.dense_documents, include_texts=False)
    queries = load_embeddings(args.dense_queries, include_texts=False)
    expected_documents = verify_expected_ids(
        documents.ids,
        args.expected_document_ids,
        label='document',
        mode=getattr(args, 'expected_document_id_mode', 'order'),
    )
    expected_queries = verify_expected_ids(
        queries.ids,
        args.expected_query_ids,
        label='query',
        mode=getattr(args, 'expected_query_id_mode', 'order'),
    )
    basis, explained_energy = load_principal_basis(
        args.projection_basis,
        dimensions=args.dimensions,
        report_dimensions=(args.dimensions,),
    )
    document_vectors = l2_normalize(documents.vectors)
    query_vectors = l2_normalize(queries.vectors)
    if basis.shape[0] != document_vectors.shape[1]:
        raise ValueError('basis and dense embedding widths differ')
    projected_documents = (
        document_vectors @ basis[:, :args.dimensions]
    ).astype(np.float32, copy=False)
    projected_queries = (
        query_vectors @ basis[:, :args.dimensions]
    ).astype(np.float32, copy=False)
    quantized = quantize_rows(projected_documents, bits=4)

    temporary = args.output_dir.with_name(args.output_dir.name + '.partial')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    document_ids_path = temporary / 'document_ids.txt'
    document_codes_path = temporary / 'document_codes.u4.bin'
    document_scales_path = temporary / 'document_scales.f32.bin'
    query_ids_path = temporary / 'query_ids.txt'
    query_vectors_path = temporary / 'query_vectors.f32.bin'
    write_ids(document_ids_path, documents.ids)
    quantized.values.tofile(document_codes_path)
    write_float32(document_scales_path, quantized.scales)
    write_ids(query_ids_path, queries.ids)
    write_float32(query_vectors_path, projected_queries)

    manifest: dict[str, Any] = {
        'schema': SCHEMA,
        'dataset': args.dataset,
        'dimensions': args.dimensions,
        'quantization': {
            'bits': 4,
            'code_offset': 7,
            'packing': 'low_dimension_in_low_nibble',
            'scale_dtype': 'little_endian_float32',
            'bytes_per_document': quantized.bytes_per_row,
        },
        'counts': {
            'documents': len(documents.ids),
            'queries': len(queries.ids),
        },
        'projection': {
            'method': 'shared_uncentered_pca_on_l2_normalized_dense_vectors',
            'basis': file_identity(args.projection_basis),
            'explained_document_energy': explained_energy[str(args.dimensions)],
        },
        'sources': {
            'dense_documents': file_identity(args.dense_documents),
            'dense_queries': file_identity(args.dense_queries),
            'expected_document_ids': expected_documents,
            'expected_query_ids': expected_queries,
        },
        'artifacts': {
            'document_ids': artifact_identity(
                document_ids_path,
                rows=len(documents.ids),
                width=1,
            ),
            'document_codes': artifact_identity(
                document_codes_path,
                rows=len(documents.ids),
                width=quantized.values.shape[1],
            ),
            'document_scales': artifact_identity(
                document_scales_path,
                rows=len(documents.ids),
                width=1,
            ),
            'query_ids': artifact_identity(
                query_ids_path,
                rows=len(queries.ids),
                width=1,
            ),
            'query_vectors': artifact_identity(
                query_vectors_path,
                rows=len(queries.ids),
                width=args.dimensions,
            ),
        },
        'supervision': 'dense documents only; no qrels or dataset labels',
    }
    for row in manifest['artifacts'].values():
        row['path'] = Path(str(row['path'])).name
    (temporary / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(args.output_dir)
    return manifest


def main() -> None:
    payload = materialize(parse_args())
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
