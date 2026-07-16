#!/usr/bin/env python3
"""Verify an exported M1960 surface before native publication."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_CHECKPOINT_SHA256 = (
    '49dfd1e8de9cbbe270c1f98793157101f1892cf3dd32d10033ead66d47e2360b'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface-dir', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument(
        '--expected-checkpoint-sha256',
        default=DEFAULT_CHECKPOINT_SHA256,
    )
    parser.add_argument('--document-active-k', type=int, default=64)
    parser.add_argument('--query-active-k', type=int, default=80)
    parser.add_argument('--feature-dim', type=int, default=16384)
    parser.add_argument('--input-dim', type=int, default=1024)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def expected_output_names(dataset: str) -> set[str]:
    return {
        f'{dataset}.document_ids.txt',
        f'{dataset}.latent_bm25.documents.npz',
        f'{dataset}.latent_bm25.queries.jsonl',
        f'{dataset}.latent_bm25.queries.npz',
        f'{dataset}.query_ids.txt',
        f'{dataset}.sae.documents.npz',
        f'{dataset}.sae.queries.jsonl',
        f'{dataset}.sae.queries.npz',
    }


def require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f'{label} mismatch: {actual!r} != {expected!r}')


def verify_manifest(
    surface_dir: Path,
    *,
    dataset: str,
    expected_checkpoint_sha256: str,
    document_active_k: int,
    query_active_k: int,
    feature_dim: int,
    input_dim: int,
) -> dict[str, Any]:
    manifest_path = surface_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict):
        raise ValueError('M1960 manifest must be a JSON object')

    require_equal(
        manifest.get('schema'),
        'm1960_m190_checkpoint_surface_v1',
        'manifest schema',
    )
    checkpoint = manifest.get('checkpoint') or {}
    checkpoint_signature = checkpoint.get('signature') or {}
    require_equal(
        checkpoint_signature.get('sha256'),
        expected_checkpoint_sha256,
        'checkpoint SHA-256',
    )

    config = manifest.get('config') or {}
    expected_config = {
        'dataset': dataset,
        'document_active_k': document_active_k,
        'feature_dim': feature_dim,
        'input_dim': input_dim,
        'pplx_model': 'perplexity-ai/pplx-embed-v1-0.6B',
        'pplx_prefix': '',
        'query_active_k': query_active_k,
        'query_k3': 8.0,
    }
    for key, expected in expected_config.items():
        require_equal(config.get(key), expected, f'config.{key}')

    outputs = manifest.get('outputs') or []
    if not isinstance(outputs, list):
        raise ValueError('manifest outputs must be a list')
    output_by_name = {
        str(output.get('name')): output
        for output in outputs
        if isinstance(output, dict)
    }
    require_equal(
        set(output_by_name),
        expected_output_names(dataset),
        'output names',
    )
    for name, signature in output_by_name.items():
        path = surface_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        require_equal(path.stat().st_size, signature.get('size'), f'{name} size')
        require_equal(
            sha256_file(path),
            signature.get('sha256'),
            f'{name} SHA-256',
        )

    stats = manifest.get('stats') or {}
    raw_documents = stats.get('raw_documents') or {}
    latent_documents = stats.get('latent_documents') or {}
    raw_queries = stats.get('raw_queries') or {}
    latent_queries = stats.get('latent_queries') or {}
    for label, row, active_k in (
        ('raw_documents', raw_documents, document_active_k),
        ('latent_documents', latent_documents, document_active_k),
        ('raw_queries', raw_queries, query_active_k),
        ('latent_queries', latent_queries, query_active_k),
    ):
        require_equal(row.get('columns'), feature_dim, f'{label}.columns')
        require_equal(row.get('empty_rows'), 0, f'{label}.empty_rows')
        if int(row.get('rows') or 0) <= 0:
            raise ValueError(f'{label}.rows must be positive')
        if int(row.get('max_nnz') or 0) > active_k:
            raise ValueError(f'{label}.max_nnz exceeds active-k')
    for key in ('rows', 'nnz'):
        require_equal(
            raw_documents.get(key),
            latent_documents.get(key),
            f'document {key}',
        )
        require_equal(
            raw_queries.get(key),
            latent_queries.get(key),
            f'query {key}',
        )

    inputs = manifest.get('inputs') or {}
    for label in ('documents', 'qrels', 'queries'):
        signature = inputs.get(label) or {}
        if not signature.get('sha256') or int(signature.get('size') or 0) <= 0:
            raise ValueError(f'input {label} is not signature-bound')

    return {
        'checkpoint_sha256': expected_checkpoint_sha256,
        'dataset': dataset,
        'document_count': int(raw_documents['rows']),
        'output_count': len(outputs),
        'query_count': int(raw_queries['rows']),
        'schema': manifest['schema'],
        'status': 'verified',
    }


def main() -> int:
    args = parse_args()
    result = verify_manifest(
        args.surface_dir,
        dataset=args.dataset,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        document_active_k=args.document_active_k,
        query_active_k=args.query_active_k,
        feature_dim=args.feature_dim,
        input_dim=args.input_dim,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
