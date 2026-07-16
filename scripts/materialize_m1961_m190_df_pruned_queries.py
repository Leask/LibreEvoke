#!/usr/bin/env python3
"""Materialize or verify fixed-DF M190 query surfaces for M1961."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


SCHEMA = 'ii42_m1961_m190_df_pruned_queries_v2'
THRESHOLD = 0.12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument(
        '--run-root',
        type=Path,
        default=Path(
            '/Volumes/Betty/II42/'
            'm1960-historical-selftrain-replay-v1'
        ),
    )
    parser.add_argument('--verify-only', action='store_true')
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        'path': str(path),
        'sha256': sha256_file(path),
        'size': int(stat.st_size),
    }


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'expected JSON object: {path}')
    return value


def touch_stats(values: np.ndarray) -> dict[str, float | int]:
    if values.ndim != 1 or values.size == 0:
        raise ValueError('touch values must be a non-empty vector')
    return {
        'maximum': int(values.max()),
        'mean': float(values.mean()),
        'p50': float(np.percentile(values, 50)),
        'p95': float(np.percentile(values, 95)),
    }


def output_paths(run_root: Path, dataset: str) -> tuple[Path, Path]:
    output_dir = run_root / 'derived' / 'm1961'
    return (
        output_dir / f'{dataset}.sae_df012.queries.jsonl',
        output_dir / f'{dataset}.sae_df012.manifest.json',
    )


def validate_row(
    row: dict[str, Any],
    *,
    expected_id: str,
    expected_indices: np.ndarray,
    expected_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if str(row.get('id')) != expected_id:
        raise ValueError(
            f'query ID mismatch: expected={expected_id} got={row.get("id")}'
        )
    atom_ids = np.asarray(row.get('atom_ids'), dtype=np.int64)
    atom_impacts = np.asarray(row.get('atom_impacts'), dtype=np.float64)
    if atom_ids.ndim != 1 or atom_impacts.ndim != 1:
        raise ValueError(f'{expected_id}: atom arrays must be one-dimensional')
    if atom_ids.size != atom_impacts.size or atom_ids.size == 0:
        raise ValueError(f'{expected_id}: invalid atom array lengths')
    if len(set(atom_ids.tolist())) != atom_ids.size:
        raise ValueError(f'{expected_id}: duplicate atom IDs')
    if not np.array_equal(atom_ids, expected_indices):
        raise ValueError(f'{expected_id}: JSONL/CSR atom supports differ')
    if not np.allclose(atom_impacts, expected_values, rtol=1.0e-6, atol=1.0e-7):
        raise ValueError(f'{expected_id}: JSONL/CSR atom impacts differ')
    if not np.isfinite(atom_impacts).all():
        raise ValueError(f'{expected_id}: non-finite atom impacts')
    return atom_ids, atom_impacts


def materialize(run_root: Path, dataset: str) -> dict[str, Any]:
    surface_dir = run_root / 'surfaces' / dataset
    documents_path = surface_dir / f'{dataset}.sae.documents.npz'
    queries_path = surface_dir / f'{dataset}.sae.queries.npz'
    query_jsonl_path = surface_dir / f'{dataset}.sae.queries.jsonl'
    query_ids_path = surface_dir / f'{dataset}.query_ids.txt'
    source_manifest_path = surface_dir / 'manifest.json'
    output_path, manifest_path = output_paths(run_root, dataset)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    documents = sparse.load_npz(documents_path).tocsr()
    queries = sparse.load_npz(queries_path).tocsr()
    if documents.shape[1] != queries.shape[1]:
        raise ValueError(f'{dataset}: document/query atom spaces differ')
    document_frequency = np.bincount(
        documents.indices,
        minlength=documents.shape[1],
    ).astype(np.int64, copy=False)
    maximum_df = int(THRESHOLD * documents.shape[0])
    query_ids = query_ids_path.read_text(encoding='utf-8').splitlines()
    if len(query_ids) != queries.shape[0] or len(query_ids) != len(set(query_ids)):
        raise ValueError(f'{dataset}: invalid query ID file')

    source_nnz = 0
    retained_nnz = 0
    source_touches = 0
    retained_touches = 0
    zero_query_count = 0
    source_touch_values = np.empty(len(query_ids), dtype=np.int64)
    retained_touch_values = np.empty(len(query_ids), dtype=np.int64)
    temporary_path = output_path.with_suffix(output_path.suffix + '.tmp')
    with (
        query_jsonl_path.open('r', encoding='utf-8') as source,
        temporary_path.open('w', encoding='utf-8') as target,
    ):
        row_count = 0
        for row_count, (line, query_id) in enumerate(
            zip(source, query_ids, strict=True),
            start=1,
        ):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{dataset}: query JSONL row is not an object')
            matrix_index = row_count - 1
            start = int(queries.indptr[matrix_index])
            end = int(queries.indptr[matrix_index + 1])
            atom_ids, atom_impacts = validate_row(
                row,
                expected_id=query_id,
                expected_indices=queries.indices[start:end],
                expected_values=queries.data[start:end],
            )
            allowed = document_frequency[atom_ids] <= maximum_df
            kept_ids = atom_ids[allowed]
            kept_impacts = atom_impacts[allowed]
            if kept_ids.size == 0:
                zero_query_count += 1
            source_nnz += int(atom_ids.size)
            retained_nnz += int(kept_ids.size)
            query_source_touches = int(document_frequency[atom_ids].sum())
            query_retained_touches = int(document_frequency[kept_ids].sum())
            source_touches += query_source_touches
            retained_touches += query_retained_touches
            source_touch_values[matrix_index] = query_source_touches
            retained_touch_values[matrix_index] = query_retained_touches
            row['atom_ids'] = kept_ids.tolist()
            row['atom_impacts'] = kept_impacts.tolist()
            metadata = row.get('metadata')
            if not isinstance(metadata, dict):
                metadata = {}
            metadata = dict(metadata)
            metadata.update({
                'df_source': 'complete_document_support',
                'maximum_df': maximum_df,
                'maximum_df_ratio': THRESHOLD,
                'route': 'm1961_m190_raw_sae_df012',
            })
            row['metadata'] = metadata
            target.write(
                json.dumps(row, separators=(',', ':'), sort_keys=True) + '\n'
            )
    if row_count != len(query_ids):
        raise ValueError(f'{dataset}: query JSONL ended early')
    if zero_query_count:
        temporary_path.unlink(missing_ok=True)
        raise ValueError(f'{dataset}: fixed DF policy produced empty queries')
    os.replace(temporary_path, output_path)

    source_manifest = load_json(source_manifest_path)
    source_touch_stats = touch_stats(source_touch_values)
    retained_touch_stats = touch_stats(retained_touch_values)
    payload = {
        'config': {
            'dataset': dataset,
            'maximum_df': maximum_df,
            'maximum_df_ratio': THRESHOLD,
            'qrels_used': False,
        },
        'inputs': {
            'documents': signature(documents_path),
            'queries': signature(queries_path),
            'query_ids': signature(query_ids_path),
            'query_jsonl': signature(query_jsonl_path),
            'source_manifest': signature(source_manifest_path),
        },
        'lineage': {
            'checkpoint_sha256': source_manifest['checkpoint']['signature'][
                'sha256'
            ],
            'source_schema': source_manifest['schema'],
        },
        'output': signature(output_path),
        'schema': SCHEMA,
        'stats': {
            'document_count': int(documents.shape[0]),
            'query_count': len(query_ids),
            'retained_nnz': retained_nnz,
            'retained_nnz_ratio': retained_nnz / max(source_nnz, 1),
            'retained_touch_stats': retained_touch_stats,
            'retained_touches': retained_touches,
            'retained_touch_ratio': retained_touches / max(source_touches, 1),
            'source_nnz': source_nnz,
            'source_touch_stats': source_touch_stats,
            'source_touches': source_touches,
            'touch_reduction': {
                'mean': 1.0 - (
                    float(retained_touch_stats['mean'])
                    / max(float(source_touch_stats['mean']), 1.0)
                ),
                'p95': 1.0 - (
                    float(retained_touch_stats['p95'])
                    / max(float(source_touch_stats['p95']), 1.0)
                ),
            },
            'zero_query_count': zero_query_count,
        },
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return payload


def verify(run_root: Path, dataset: str) -> dict[str, Any]:
    output_path, manifest_path = output_paths(run_root, dataset)
    manifest = load_json(manifest_path)
    if manifest.get('schema') != SCHEMA:
        raise ValueError(f'{dataset}: unexpected derived query schema')
    config = manifest.get('config')
    if config != {
        'dataset': dataset,
        'maximum_df': int(
            THRESHOLD
            * int(manifest['stats']['document_count'])
        ),
        'maximum_df_ratio': THRESHOLD,
        'qrels_used': False,
    }:
        raise ValueError(f'{dataset}: derived query config differs')
    for recorded in manifest['inputs'].values():
        current = signature(Path(str(recorded['path'])))
        if current != recorded:
            raise ValueError(f'{dataset}: derived query input signature differs')
    if signature(output_path) != manifest['output']:
        raise ValueError(f'{dataset}: derived query output signature differs')
    lines = output_path.read_text(encoding='utf-8').splitlines()
    if len(lines) != int(manifest['stats']['query_count']):
        raise ValueError(f'{dataset}: derived query row count differs')
    for line in lines:
        row = json.loads(line)
        if not row.get('atom_ids'):
            raise ValueError(f'{dataset}: empty derived query support')
    return manifest


def main() -> int:
    args = parse_args()
    payload = (
        verify(args.run_root, args.dataset)
        if args.verify_only
        else materialize(args.run_root, args.dataset)
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
