#!/usr/bin/env python3
"""Verify a recovered historical M150 PPLX embedding artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any, Iterable


SCHEMA = 'm1960_historical_embedding_artifact_verification_v1'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', type=Path, required=True)
    parser.add_argument('--queries', type=Path, required=True)
    parser.add_argument('--qrels', type=Path, required=True)
    parser.add_argument('--prepare-summary', type=Path)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--dataset', default='msmarco')
    parser.add_argument('--expected-document-rows', type=int, required=True)
    parser.add_argument('--expected-document-size', type=int)
    parser.add_argument('--expected-documents-sha256')
    parser.add_argument('--expected-query-rows', type=int, required=True)
    parser.add_argument('--expected-qrel-pairs', type=int, required=True)
    parser.add_argument('--expected-query-id-digest')
    parser.add_argument('--expected-queries-sha256')
    parser.add_argument('--expected-qrels-sha256')
    parser.add_argument('--embedding-dim', type=int, default=1024)
    parser.add_argument('--sample-every', type=int, default=100000)
    parser.add_argument('--progress-every', type=int, default=1000000)
    return parser.parse_args()


def require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f'{label} mismatch: {actual!r} != {expected!r}')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(64 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def file_signature(path: Path, sha256: str | None = None) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        'path': str(path.resolve()),
        'sha256': sha256 or sha256_file(path),
        'size': path.stat().st_size,
        'symlink': path.is_symlink(),
    }


def query_id_digest(query_ids: Iterable[str]) -> str:
    serialized = b''.join(
        query_id.encode('utf-8') + b'\0'
        for query_id in sorted(query_ids)
    )
    return hashlib.sha256(serialized).hexdigest()


def parse_qrels(
    path: Path,
    *,
    dataset: str,
    expected_document_rows: int,
) -> tuple[dict[str, dict[str, float]], set[int]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or not payload:
        raise ValueError('qrels must be a non-empty JSON object')

    query_prefix = f'beir15:{dataset}:q:'
    document_prefix = f'beir15:{dataset}:d:'
    document_indices: set[int] = set()
    normalized: dict[str, dict[str, float]] = {}
    for query_id, document_relevances in payload.items():
        if not str(query_id).startswith(query_prefix):
            raise ValueError(f'invalid qrel query id: {query_id}')
        if not isinstance(document_relevances, dict):
            raise ValueError(f'invalid qrel row: {query_id}')
        normalized_row: dict[str, float] = {}
        for document_id, relevance in document_relevances.items():
            if not str(document_id).startswith(document_prefix):
                raise ValueError(f'invalid qrel document id: {document_id}')
            document_index = int(str(document_id)[len(document_prefix):])
            if not 0 <= document_index < expected_document_rows:
                raise ValueError(
                    f'qrel document index out of range: {document_index}'
                )
            numeric_relevance = float(relevance)
            if not math.isfinite(numeric_relevance) or numeric_relevance <= 0:
                raise ValueError(
                    f'invalid qrel relevance for {query_id}/{document_id}'
                )
            document_indices.add(document_index)
            normalized_row[str(document_id)] = numeric_relevance
        normalized[str(query_id)] = normalized_row
    return normalized, document_indices


def validate_embedding_row(
    row: dict[str, Any],
    *,
    expected_id: str,
    dataset: str,
    embedding_dim: int,
) -> dict[str, Any]:
    require_equal(row.get('id'), expected_id, 'embedding row id')
    embedding = row.get('embedding')
    if not isinstance(embedding, list):
        raise ValueError(f'{expected_id}: embedding is not a list')
    require_equal(len(embedding), embedding_dim, f'{expected_id} dimension')
    values = [float(value) for value in embedding]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f'{expected_id}: embedding contains non-finite values')

    metadata = row.get('metadata') or {}
    metadata_dataset = metadata.get('beir_dataset', metadata.get('dataset'))
    if metadata_dataset is not None:
        require_equal(
            metadata_dataset,
            dataset,
            f'{expected_id} metadata dataset',
        )
    expected_raw_id = expected_id.rsplit(':', maxsplit=1)[-1]
    metadata_raw_id = metadata.get(
        'raw_id',
        metadata.get('raw_query_id', metadata.get('raw_document_id')),
    )
    if metadata_raw_id is not None:
        require_equal(
            str(metadata_raw_id),
            expected_raw_id,
            f'{expected_id} metadata raw id',
        )
    m150_source = metadata.get('m150_source')
    if m150_source is not None:
        require_equal(
            m150_source,
            'beir15_full_corpus',
            f'{expected_id} M150 source',
        )
    packed = struct.pack(f'<{embedding_dim}f', *values)
    return {
        'embedding_dim': len(values),
        'embedding_float32_sha256': hashlib.sha256(packed).hexdigest(),
        'embedding_l2': math.sqrt(sum(value * value for value in values)),
        'embedding_prefix': values[:16],
        'id': expected_id,
    }


def iter_complete_lines(path: Path) -> Iterable[tuple[bytes, bytes]]:
    """Yield complete lines while exposing raw chunks for one-pass hashing."""
    carry = b''
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(64 * 1024 * 1024), b''):
            data = carry + chunk
            lines = data.split(b'\n')
            carry = lines.pop()
            yield chunk, b'\n'.join(lines)
        if carry:
            yield b'', carry


def scan_documents(
    path: Path,
    *,
    dataset: str,
    expected_rows: int,
    embedding_dim: int,
    qrel_indices: set[int],
    sample_every: int,
    progress_every: int,
) -> dict[str, Any]:
    if sample_every <= 0:
        raise ValueError('sample_every must be positive')
    sample_indices = set(range(0, expected_rows, sample_every))
    anchor_indices = {0, expected_rows // 2, expected_rows - 1}
    validation_indices = sample_indices | anchor_indices | qrel_indices
    anchors: dict[str, dict[str, Any]] = {}
    digest = hashlib.sha256()
    row_index = 0
    sampled_rows = 0
    qrel_rows = 0
    started = time.monotonic()

    for raw_chunk, complete_lines in iter_complete_lines(path):
        digest.update(raw_chunk)
        if not complete_lines:
            continue
        for raw_line in complete_lines.split(b'\n'):
            if not raw_line:
                raise ValueError(f'empty document row at index {row_index}')
            if row_index in validation_indices:
                row = json.loads(raw_line)
                expected_id = f'beir15:{dataset}:d:{row_index}'
                identity = validate_embedding_row(
                    row,
                    expected_id=expected_id,
                    dataset=dataset,
                    embedding_dim=embedding_dim,
                )
                sampled_rows += 1
                if row_index in qrel_indices:
                    qrel_rows += 1
                if row_index in anchor_indices:
                    anchors[str(row_index)] = identity
            row_index += 1
            if progress_every > 0 and row_index % progress_every == 0:
                elapsed = max(time.monotonic() - started, 1.0e-9)
                rate = row_index / elapsed
                print(
                    f'[m1960-historical-verify] documents={row_index} '
                    f'rows_per_second={rate:.1f}',
                    file=sys.stderr,
                    flush=True,
                )

    require_equal(row_index, expected_rows, 'document row count')
    require_equal(qrel_rows, len(qrel_indices), 'qrel document sample count')
    require_equal(set(anchors), {str(index) for index in anchor_indices}, 'anchors')
    return {
        'anchors': anchors,
        'qrel_document_rows_verified': qrel_rows,
        'rows': row_index,
        'sampled_rows': sampled_rows,
        'sha256': digest.hexdigest(),
    }


def scan_queries(
    path: Path,
    *,
    dataset: str,
    embedding_dim: int,
) -> dict[str, Any]:
    query_ids: list[str] = []
    identities: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for raw_line in handle:
            digest.update(raw_line)
            if not raw_line.strip():
                raise ValueError(f'empty query row at index {len(query_ids)}')
            row = json.loads(raw_line)
            query_id = str(row.get('id'))
            if not query_id.startswith(f'beir15:{dataset}:q:'):
                raise ValueError(f'invalid query id: {query_id}')
            identities.append(
                validate_embedding_row(
                    row,
                    expected_id=query_id,
                    dataset=dataset,
                    embedding_dim=embedding_dim,
                )
            )
            query_ids.append(query_id)
    if len(set(query_ids)) != len(query_ids):
        raise ValueError('query ids are not unique')
    return {
        'first': identities[0] if identities else None,
        'id_digest': query_id_digest(query_ids),
        'ids': query_ids,
        'last': identities[-1] if identities else None,
        'rows': len(query_ids),
        'sha256': digest.hexdigest(),
    }


def verify_prepare_summary(
    path: Path,
    *,
    dataset: str,
    expected_document_rows: int,
    expected_query_rows: int,
    expected_qrel_pairs: int,
    embedding_dim: int,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    expected = {
        'dataset': dataset,
        'doc_ids_in_materialized_root': expected_document_rows,
        'embedded_query_dim': embedding_dim,
        'embedded_query_rows': expected_query_rows,
        'materialized_qrels': expected_qrel_pairs,
        'materialized_queries': expected_query_rows,
        'missing_doc_qrels': 0,
        'missing_qrel_queries_after_embedding': 0,
        'missing_query_qrels': 0,
        'split': 'test',
    }
    for key, value in expected.items():
        require_equal(payload.get(key), value, f'prepare summary {key}')
    linked_documents = str(payload.get('linked_documents_jsonl') or '')
    if '/m150-beir-full-pplx/' not in linked_documents:
        raise ValueError('prepare summary is not linked to the M150 PPLX root')
    return payload


def verify_artifact(
    *,
    documents: Path,
    queries: Path,
    qrels: Path,
    prepare_summary: Path | None,
    dataset: str,
    expected_document_rows: int,
    expected_document_size: int | None,
    expected_documents_sha256: str | None,
    expected_query_rows: int,
    expected_qrel_pairs: int,
    expected_query_id_digest: str | None,
    expected_queries_sha256: str | None,
    expected_qrels_sha256: str | None,
    embedding_dim: int,
    sample_every: int,
    progress_every: int,
) -> dict[str, Any]:
    if documents.is_symlink():
        raise ValueError('documents artifact must be a physical file')
    if expected_document_size is not None:
        require_equal(
            documents.stat().st_size,
            expected_document_size,
            'document file size',
        )

    qrels_payload, qrel_indices = parse_qrels(
        qrels,
        dataset=dataset,
        expected_document_rows=expected_document_rows,
    )
    qrel_pairs = sum(len(row) for row in qrels_payload.values())
    require_equal(qrel_pairs, expected_qrel_pairs, 'qrel pair count')
    qrels_signature = file_signature(qrels)
    if expected_qrels_sha256 is not None:
        require_equal(
            qrels_signature['sha256'],
            expected_qrels_sha256,
            'qrels SHA-256',
        )

    query_scan = scan_queries(
        queries,
        dataset=dataset,
        embedding_dim=embedding_dim,
    )
    require_equal(query_scan['rows'], expected_query_rows, 'query row count')
    require_equal(
        set(query_scan['ids']),
        set(qrels_payload),
        'query/qrels ids',
    )
    if expected_query_id_digest is not None:
        require_equal(
            query_scan['id_digest'],
            expected_query_id_digest,
            'query id digest',
        )
    if expected_queries_sha256 is not None:
        require_equal(
            query_scan['sha256'],
            expected_queries_sha256,
            'queries SHA-256',
        )

    document_scan = scan_documents(
        documents,
        dataset=dataset,
        expected_rows=expected_document_rows,
        embedding_dim=embedding_dim,
        qrel_indices=qrel_indices,
        sample_every=sample_every,
        progress_every=progress_every,
    )
    if expected_documents_sha256 is not None:
        require_equal(
            document_scan['sha256'],
            expected_documents_sha256,
            'documents SHA-256',
        )
    summary_payload = None
    summary_signature = None
    if prepare_summary is not None:
        summary_payload = verify_prepare_summary(
            prepare_summary,
            dataset=dataset,
            expected_document_rows=expected_document_rows,
            expected_query_rows=expected_query_rows,
            expected_qrel_pairs=expected_qrel_pairs,
            embedding_dim=embedding_dim,
        )
        summary_signature = file_signature(prepare_summary)

    return {
        'checks': {
            'document_anchors_valid': True,
            'document_rows_valid': True,
            'document_samples_valid': True,
            'documents_are_physical': True,
            'embedding_dimensions_valid': True,
            'prepare_summary_valid': prepare_summary is not None,
            'qrel_documents_valid': True,
            'query_qrel_identity_valid': True,
        },
        'dataset': dataset,
        'decision': 'accept_recovered_historical_artifact',
        'documents': {
            **document_scan,
            'signature': file_signature(
                documents,
                sha256=str(document_scan['sha256']),
            ),
        },
        'embedding_dim': embedding_dim,
        'prepare_summary': {
            'payload': summary_payload,
            'signature': summary_signature,
        },
        'provenance': {
            'artifact_class': 'betty_recovered_historical_m150_pplx',
            'cross_hardware_rematerialization': False,
            'postgres_halfvec_export': False,
        },
        'qrels': {
            'pairs': qrel_pairs,
            'queries': len(qrels_payload),
            'signature': qrels_signature,
        },
        'queries': {
            **query_scan,
            'signature': file_signature(
                queries,
                sha256=str(query_scan['sha256']),
            ),
        },
        'schema': SCHEMA,
    }


def main() -> int:
    args = parse_args()
    payload = verify_artifact(
        documents=args.documents,
        queries=args.queries,
        qrels=args.qrels,
        prepare_summary=args.prepare_summary,
        dataset=args.dataset,
        expected_document_rows=args.expected_document_rows,
        expected_document_size=args.expected_document_size,
        expected_documents_sha256=args.expected_documents_sha256,
        expected_query_rows=args.expected_query_rows,
        expected_qrel_pairs=args.expected_qrel_pairs,
        expected_query_id_digest=args.expected_query_id_digest,
        expected_queries_sha256=args.expected_queries_sha256,
        expected_qrels_sha256=args.expected_qrels_sha256,
        embedding_dim=args.embedding_dim,
        sample_every=args.sample_every,
        progress_every=args.progress_every,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    print(payload['decision'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
