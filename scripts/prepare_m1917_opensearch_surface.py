#!/usr/bin/env python3
"""Package a validated M1640 OpenSearch cache for M1917 publication."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from scipy import sparse

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1520_ursi_posting_surface import load_qrels  # noqa: E402
from build_m1520_ursi_codebook import iter_text_rows  # noqa: E402
from research_sae_m1640_splade_engine_control import (  # noqa: E402
    canonical_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--documents-manifest', type=Path, required=True)
    parser.add_argument('--queries-manifest', type=Path, required=True)
    parser.add_argument('--documents-jsonl', type=Path, required=True)
    parser.add_argument('--queries-jsonl', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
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


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'invalid cache manifest: {path}')
    return payload


def validate_cache_manifest(
    manifest: dict[str, Any],
    *,
    source: Path,
    kind: str,
) -> None:
    source_row = manifest.get('input')
    if not isinstance(source_row, dict):
        raise ValueError(f'{kind} cache manifest lacks input signature')
    if int(source_row.get('size', -1)) != source.stat().st_size:
        raise ValueError(f'{kind} cache source size mismatch')
    expected_length = 256 if kind == 'documents' else 128
    if int(manifest.get('max_length', -1)) != expected_length:
        raise ValueError(f'{kind} cache max length mismatch')
    if manifest.get('zero_special_token_dimensions') is not True:
        raise ValueError(f'{kind} cache did not zero special dimensions')


def write_ids(path: Path, values: list[str]) -> None:
    path.write_text(''.join(f'{value}\n' for value in values), encoding='utf-8')


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists():
        raise FileExistsError(f'refusing to overwrite {args.output_dir}')
    doc_manifest = load_manifest(args.documents_manifest)
    query_manifest = load_manifest(args.queries_manifest)
    validate_cache_manifest(
        doc_manifest,
        source=args.documents_jsonl,
        kind='documents',
    )
    validate_cache_manifest(
        query_manifest,
        source=args.queries_jsonl,
        kind='queries',
    )
    document_rows = canonical_rows(
        list(iter_text_rows(args.documents_jsonl, allow_empty=True)),
        dataset=args.dataset,
        kind='d',
    )
    query_rows = canonical_rows(
        list(iter_text_rows(args.queries_jsonl)),
        dataset=args.dataset,
        kind='q',
    )
    qrels = load_qrels(args.qrels, args.dataset)
    query_rows = [row for row in query_rows if row.row_id in qrels]
    documents = sparse.load_npz(args.documents).tocsr()
    queries = sparse.load_npz(args.queries).tocsr()
    if documents.shape != (len(document_rows), 30522):
        raise ValueError('OpenSearch document matrix shape mismatch')
    if queries.shape != (len(query_rows), 30522):
        raise ValueError('OpenSearch query matrix shape mismatch')
    if {row.row_id for row in query_rows} != set(qrels):
        raise ValueError('OpenSearch query rows do not equal qrels query set')

    args.output_dir.mkdir(parents=True)
    prefix = args.output_dir / args.dataset
    shutil.copy2(args.documents, prefix.with_suffix('.documents.npz'))
    shutil.copy2(args.queries, prefix.with_suffix('.queries.npz'))
    shutil.copy2(args.qrels, prefix.with_suffix('.quality_qrels.json'))
    write_ids(
        prefix.with_suffix('.document_ids.txt'),
        [row.row_id for row in document_rows],
    )
    write_ids(
        prefix.with_suffix('.query_ids.txt'),
        [row.row_id for row in query_rows],
    )
    payload = {
        'cache_manifests': {
            'documents': doc_manifest,
            'queries': query_manifest,
        },
        'dataset': args.dataset,
        'document_count': len(document_rows),
        'documents': signature(prefix.with_suffix('.documents.npz')),
        'model_id': (
            'opensearch-project/'
            'opensearch-neural-sparse-encoding-v2-distill'
        ),
        'model_revision': (
            '269e6638b2c4f648996691f6d751495285d8f330'
        ),
        'qrels_query_count': len(qrels),
        'queries': signature(prefix.with_suffix('.queries.npz')),
        'query_count': len(query_rows),
        'schema': 'm1917_opensearch_surface_v1',
        'source_documents': signature(args.documents_jsonl),
        'source_qrels': signature(args.qrels),
        'source_queries': signature(args.queries_jsonl),
    }
    (args.output_dir / 'manifest.json').write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return payload


def main() -> int:
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
